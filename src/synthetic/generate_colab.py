"""Generate candidate batches using public, keyless models; never auto-accept."""
import sys as _s, pathlib as _p; _s.path[:0] = [str(_d) for _d in _p.Path(__file__).resolve().parent.parent.iterdir() if _d.is_dir() and not _d.name.startswith('_')]
import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image

SMS_MODEL="Qwen/Qwen2.5-1.5B-Instruct"
CARS_MODEL="stabilityai/sd-turbo"
CAR_WEIGHTS="https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt"
HAM=("meeting a friend","commute change","household reminder","collecting an item","personal apology",
     "family update","school project","a routine service confirmation","an appointment reminder without an action request",
     "a parcel status with no link or demand")
SPAM=("store discount","public promotional mailing list","paid ringtone SMS with a clear per-message price",
      "paid weekly text subscription with a clear price","contest invitation for a voucher","sale on sporting goods",
      "class promotion","delivery service advertisement","advertised subscription offer","clearance campaign")
SCENES=("suburban driveway in overcast weather","street with parallel parking after light rain",
        "parking lot photographed from a pedestrian bridge","car stopped at a junction at dusk",
        "side view of a sedan on a dry city street","winter street with plowed snow",
        "close front three-quarter view of a car parked at the curb","wide shot of cars in a residential street",
        "a parking area from a low camera angle","row of compact cars parked near a brick building")
CARS=("white sedan","red hatchback","silver crossover","dark blue station wagon","gray compact car","green coupe")
SYSTEM="Generate fictional English SMS for academic classification, not real targets. No real contact details, real domains, brand names, account alerts, payment or credential requests. Use only example.org if a link is needed. Return SMS text only."

def normalize(text):
    text=re.sub(r"https?://\S+|\bwww\.\S+|[\w.+-]+@[\w.-]+|(?<!\w)\+?\d[\d\s()-]{6,}\d"," PLACEHOLDER ",text.lower())
    return " ".join(re.sub(r"[^a-z\s]"," ",text).split())

def read(p):
    if not p.exists():return []
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))

def save(path,rows):
    if not rows:return
    q=path.with_suffix(".tmp")
    with q.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    q.replace(path)

def sms(a,out):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    tok=AutoTokenizer.from_pretrained(SMS_MODEL)
    model=AutoModelForCausalLM.from_pretrained(SMS_MODEL,torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                                               device_map="auto")
    file=out/"sms_candidates.csv"
    records=read(file)
    seen={normalize(h["text"]) for h in records if h.get("technical_candidate")=="1"}
    tried=max((int(h["attempt"]) for h in records),default=-1)+1
    model_revision=getattr(model.config,"_commit_hash",None) or "not_exposed"
    from transformers import set_seed
    for offset in range(tried,a.attempts):
        label="ham" if offset%2==0 else "spam"
        variants=HAM if label=="ham" else SPAM
        scene=variants[(offset//2)%len(variants)]
        styles=("very short and informal","clear and neutral","one sentence","two brief clauses")
        prompt=f"Write one fictional {label} SMS, maximum 160 characters. Scenario: {scene}. Style: {styles[(offset//20)%4]}. Write only the SMS, with no tag or heading."
        seed=82000+100000*a.fold+offset
        set_seed(seed)
        ids=tok.apply_chat_template([{"role":"system","content":SYSTEM},{"role":"user","content":prompt}],
                                    tokenize=False,add_generation_prompt=True)
        tokens=tok(ids,return_tensors="pt").to(model.device)
        with torch.inference_mode():
            output=model.generate(**tokens,max_new_tokens=64,do_sample=True,temperature=.9,top_p=.90,
                                  pad_token_id=tok.eos_token_id)
        text=tok.decode(output[0][tokens.input_ids.size(1):],skip_special_tokens=True).strip().strip('"')
        key=normalize(text)
        urls=re.findall(r"https?://[^\s)]+",text)
        suspicious=(re.search(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b|(?<!\w)\+?\d[\d ()-]{6,}\d",text) or
                    any(not re.match(r"https?://(?:[a-z0-9-]+\.)?example\.org(?:/|$)",u,re.I) for u in urls))
        good=bool(key and len(text)<=180 and "\n" not in text and key not in seen and not suspicious)
        if good:seen.add(key)
        records.append(dict(fold=a.fold,id=f"synthetic_qwen_f{a.fold}_{offset:05d}",text=text,label=label,
                            method="generation",source_group=f"sms_{label}_{scene.replace(' ','_')}",parent_id="",accepted=0,
                            technical_candidate=int(good),reason="" if good else "format_duplicate_or_contact",
                            attempt=offset,seed=seed,model=SMS_MODEL,revision=model_revision,prompt=prompt))
        save(file,records)
        if (offset+1)%10==0:print(f"SMS: {offset+1}/{a.attempts}",flush=True)

def cars(a,out):
    import torch
    from diffusers import AutoPipelineForText2Image
    from huggingface_hub import model_info
    from ultralytics import YOLO
    if not torch.cuda.is_available():raise SystemExit("В Colab включите GPU; CPU для массовой генерации фото не используется.")
    revision=model_info(CARS_MODEL).sha
    pipe=AutoPipelineForText2Image.from_pretrained(CARS_MODEL,revision=revision,torch_dtype=torch.float16,variant="fp16")
    pipe.enable_model_cpu_offload()
    pipe.set_progress_bar_config(disable=True)
    import urllib.request
    weights=out/"yolo26n.pt"
    if not weights.exists():
        tmp=weights.with_suffix(".part")
        urllib.request.urlretrieve(CAR_WEIGHTS,tmp);tmp.replace(weights)
    detector=YOLO(str(weights))
    weights_sha=hashlib.sha256(weights.read_bytes()).hexdigest()
    file=out/"cars_candidates.csv"
    records=read(file)
    seen={r["sha256"] for r in records}
    tried=max((int(h["attempt"]) for h in records),default=-1)+1
    images=out/"images";images.mkdir(exist_ok=True)
    for offset in range(tried,a.attempts):
        seed=93000+100000*a.fold+offset
        i=offset%len(SCENES);car=CARS[(offset//len(SCENES))%len(CARS)]
        prompt=f"Documentary street photograph, realistic perspective and light, a {car}, {SCENES[i]}, clearly visible passenger cars, no words or readable plates."
        im=pipe(prompt,num_inference_steps=2,guidance_scale=0.0,width=512,height=512,
                generator=torch.Generator("cpu").manual_seed(seed)).images[0].convert("RGB")
        identifier=f"synthetic_sd_f{a.fold}_{offset:05d}"
        path=images/(identifier+".jpg");im.save(path,quality=92)
        result=detector.predict(np.asarray(im)[:,:,::-1].copy(),imgsz=512,conf=.35,device=0,verbose=False)[0]
        boxes=[]
        for box in result.boxes:
            if result.names[int(box.cls.item())].lower()!="car":continue
            x,y,X,Y=[max(0.,min(1.,v)) for v in box.xyxyn[0].tolist()]
            if min(X-x,Y-y)*512>=10:boxes.append([x,y,X,Y])
        sha=hashlib.sha256(path.read_bytes()).hexdigest()
        good=bool(boxes and sha not in seen)
        seen.add(sha)
        records.append(dict(fold=a.fold,id=identifier,file=path.relative_to(out).as_posix(),boxes_json=json.dumps(boxes),
                            method="generation",source_group=f"sd_turbo_scene_{i:02}",parent_id="",accepted=0,
                            technical_candidate=int(good),reason="" if good else "no_detection_or_duplicate",
                            attempt=offset,seed=seed,model=CARS_MODEL,revision=revision,
                            detector_sha256=weights_sha,prompt=prompt,sha256=sha))
        save(file,records)
        if (offset+1)%5==0:print(f"Cars: {offset+1}/{a.attempts}",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target",choices=("sms","cars"),required=True)
    p.add_argument("--attempts",type=int,default=10)
    p.add_argument("--fold",type=int,choices=range(1,6),default=1)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if not 1<=a.attempts<=100000:p.error("attempts: 1..100000")
    out=a.out/f"{a.target}_fold{a.fold}";out.mkdir(parents=True,exist_ok=True)
    (sms if a.target=="sms" else cars)(a,out)
    r=read(out/f"{a.target}_candidates.csv")
    print(dict(generated=len(r),technical_candidates=sum(i["technical_candidate"]=="1" for i in r),
               accepted=sum(i["accepted"]=="1" for i in r),labels=dict(Counter(i.get("label","car") for i in r))))

if __name__=="__main__":
    main()
