"""Produce a local synthetic pilot and validate incoming batches. Run from frame203."""
from __future__ import annotations

import sys as _s, pathlib as _p; _s.path[:0] = [str(_d) for _d in _p.Path(__file__).resolve().parent.parent.iterdir() if _d.is_dir() and not _d.name.startswith('_')]
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"work/december/synthetic"
SEED=4242

def write(path,rows):
    if not rows:return
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

CHAT=(
    "Did you leave the {object} by the {place}? I'll grab it after {event}.",
    "Could you meet me at the {place} before {event}? Text me when you're close.",
    "I've moved the {object} to the {place} so it won't get wet.",
    "Running late for {event}. Can you let the others know?",
    "I left my {object} with you yesterday. Mind bringing it to {event}?",
    "Thanks for helping with {event}. I owe you a coffee next time.",
    "Are we supposed to bring the {object} to the {place}, or can we leave it at home?",
    "Just got to the {place}. The door on the left is locked; try the other one.",
    "The {object} works now. Turns out I'd put it in backwards.",
    "I can pick you up after {event}. Wait by the {place} if it's raining.",
    "Dad says the {object} is in the car. I'll check before we leave.",
    "Didn't see your last text until {event} was over. Everything OK?",
    "Our table at the {place} is booked under my name.",
    "Bring the spare {object} if you have room. Mine's still at work.",
    "I finally remembered where I put the {object}. It was at the {place} all along.",
    "No worries about missing {event}. I'll send you my notes.",
    "Has anyone seen the {object}? I had it right before {event}.",
    "Do you want me to stop at the {place} on my way back?",
    "Sorry I woke you. I thought {event} started an hour earlier.",
    "I've got enough for both of us. Leave your {object} at home.",
)
BULK=(
    "This weekend only: save on {offer}. Browse the sale at https://shop.example.org/offers.",
    "New at Cedar Market: our {offer} range is in stock. Reply DEALS for the weekly catalogue.",
    "Join the Greenlane mailing list for {offer} offers. Text JOIN to subscribe; STOP to leave.",
    "Clearance starts Friday. See the latest prices for {offer} at https://sale.example.org.",
    "Book early for a discount on {offer} from Harbor Services. Reply QUOTE for details.",
    "Try our {offer} bundle this month. Visit https://book.example.org to see available dates.",
    "Subscribe for a paid weekly puzzle SMS. Reply PUZZLE; costs 50p per message.",
    "Get a new ringtone each day for 80p per message. Text TONES to join the service.",
    "Today's draw: enter for a chance at a {offer} voucher. Text DRAW for the entry terms.",
    "Public promotion: enter our prize draw for a voucher towards {offer}. Reply ENTRY.",
    "Bring a friend to our {offer} demo and both get a discount. Reserve at https://demo.example.org.",
    "Take home {offer} at the opening sale. Show this SMS at the checkout.",
    "Short on time? Ask about doorstep delivery for {offer}. Reply DELIVERY for our tariff.",
    "Last call for this year's {offer} workshop. Book your place at https://class.example.org.",
    "Our midweek menu includes a special on {offer}. Text MENU for the full list and prices.",
    "Text CLUB for access to daily tips and discounts on {offer}; cancel anytime with STOP.",
    "Fresh stock, lower prices on {offer}. This flyer is available at all our branches.",
    "Sign up for a free trial of our {offer} catalogue at https://trial.example.org.",
    "Want first pick of the reduced {offer} range? Join the bulletin by texting FIRST.",
    "Get an introductory deal on {offer} before the sale ends. Reply START for store details.",
)
OBJECTS=("charger","lunch box","bike lock","blue folder","thermos","train pass","camera","spare key","notebook","green scarf","folding chair","tool bag")
PLACES=("station","cafe","library","back entrance","workshop","sports hall","front desk","bus stop","ticket office","corner shop")
EVENTS=("my shift","the meeting","rehearsal","the lesson","our match","lunch","the appointment","the call","practice")
OFFERS=("garden tools","tea sets","bike lights","meal kits","language classes","desk lamps","camping gear","bread baskets","pet supplies","coffee beans","photo prints","winter gloves")

def sms(out,count,fold):
    rng=random.Random(SEED+fold)
    items=[]
    for label, src in (("ham",CHAT),("spam",BULK)):
        for t in (src*ncycles(count,len(src)))[:count]:
            text=t.format(object=rng.choice(OBJECTS),place=rng.choice(PLACES),event=rng.choice(EVENTS),offer=rng.choice(OFFERS))
            items.append(dict(fold=fold,id="",text=text,label=label,method="generation",source_group=f"scenario_{label}_{src.index(t)+1:02}",
                              parent_id="",accepted=0,generator="scenario_grammar_v1",seed=SEED+fold))
    rng.shuffle(items)
    for i,r in enumerate(items,1):r["id"]=f"synthetic_sms_f{fold}_{i:04}"
    write(out/"sms_candidates.csv",items)
    return items

def ncycles(n,k):return (n+k-1)//k

def paint_car(w,h,paint,window):
    layer=Image.new("RGBA",(w,h),(0,0,0,0))
    def pt(x,y):return (round(x*w),round(y*h))
    d=ImageDraw.Draw(layer)
    d.polygon([pt(.02,.62),pt(.22,.51),pt(.34,.18),pt(.69,.17),pt(.84,.5),pt(.96,.57),
               pt(.96,.77),pt(.91,.83),pt(.07,.84),pt(.01,.76)],fill=paint)
    d.polygon([pt(.28,.50),pt(.39,.23),pt(.51,.23),pt(.51,.50)],fill=window)
    d.polygon([pt(.54,.23),pt(.67,.23),pt(.80,.5),pt(.54,.5)],fill=window)
    d.line([pt(.08,.73),pt(.9,.73)],fill=tuple(max(0,c-48) for c in paint),width=max(1,round(h*.05)))
    for xx in (.23,.78):
        d.ellipse([pt(xx-.095,.59),pt(xx+.095,.98)],fill=(25,28,30))
        d.ellipse([pt(xx-.047,.68),pt(xx+.047,.9)],fill=(118,122,126))
    d.rounded_rectangle([pt(.84,.56),pt(.954,.65)],radius=2,fill=(245,223,151))
    d.rounded_rectangle([pt(.017,.60),pt(.09,.69)],radius=2,fill=(185,47,51))
    return layer

def scene(seed):
    rng=random.Random(seed)
    W,H=640,416
    weather=rng.choice(("sun","cloud","dusk","rain","snow"))
    palette={"sun":((145,181,206),(175,190,196),(73,78,80)),
             "cloud":((134,147,157),(168,172,174),(76,78,82)),
             "dusk":((55,67,103),(154,110,91),(50,56,70)),
             "rain":((99,113,125),(139,148,151),(65,70,78)),
             "snow":((166,176,184),(194,201,204),(100,105,109))}
    top,line,road=palette[weather]
    im=Image.new("RGB",(W,H)); d=ImageDraw.Draw(im)
    horizon=rng.randint(144,196)
    for y in range(H):
        f=y/horizon if y<horizon else 1-(y-horizon)/(H-horizon)
        a,b=(line,top) if y<horizon else (road,tuple(min(255,x+30) for x in road))
        d.line((0,y,W,y),fill=tuple(round(f*x+(1-f)*z) for x,z in zip(a,b)))
    for x in range(-10,W,24):
        h=rng.randint(15,86); w=rng.randint(13,28); shade=rng.randint(77,119)
        d.rectangle((x,horizon-h,x+w,horizon),fill=(shade,shade+7,shade+12))
        for yy in range(horizon-h+8,horizon-6,13):
            d.rectangle((x+4,yy,x+8,yy+4),fill=(157,145,116) if weather=="dusk" else (107,117,127))
    vx=rng.randrange(230,420)
    d.polygon([(vx-10,horizon),(vx+16,horizon),(W-8,H),(9,H)],fill=road)
    d.line([(vx+1,horizon),(W//2,H)],fill=(177,171,135),width=2)
    if weather=="snow":
        d.polygon([(0,horizon),(vx-10,horizon),(9,H),(0,H)],fill=(203,210,216))
        d.polygon([(vx+16,horizon),(W,horizon),(W,H),(W-8,H)],fill=(205,212,218))
    slots=[]; colors=((179,50,53),(52,82,124),(213,214,220),(62,64,69),(163,145,109),(101,124,111))
    for _ in range(rng.randint(2,7)):
        depth=rng.uniform(.22,.93)
        y=int(horizon+depth*(H-horizon)); w=int(37+131*depth); h=int(w*rng.uniform(.43,.58))
        spread=int(80+197*depth)
        x=int(vx+rng.uniform(-spread,spread)-w/2)
        slots.append((x,y-h,w,h,rng.choice(colors)))
    masks=[]
    for x,y,w,h,paint in sorted(slots,key=lambda r:r[1]+r[3]):
        layer=paint_car(w,h,paint,(65,86,103))
        if rng.random()<.5:layer=layer.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        alpha=Image.new("L",(W,H)); alpha.paste(layer.getchannel("A"),(x,y))
        shadow=alpha.filter(ImageFilter.GaussianBlur(4)).point(lambda n:n//5)
        im.paste((18,20,25),(0,4),shadow)
        for mask in masks:mask.paste(0,(0,0),alpha)
        masks.append(alpha)
        im.paste(layer,(x,y),layer)
    if weather in {"snow","rain"}:
        d=ImageDraw.Draw(im)
        for _ in range(130):
            x,y=rng.randint(0,W-1),rng.randint(0,H-1)
            if weather=="rain":d.line((x,y,x-3,y+8),fill=(145,154,164),width=1)
            else:d.ellipse((x,y,x+1,y+1),fill=(209,220,225))
    noise=np.random.default_rng(seed).normal(0,2.4,(H,W,1))
    im=Image.fromarray(np.uint8(np.clip(np.asarray(im,dtype=np.float32)+noise,0,255)))
    boxes=[]; invalid=0
    for m in masks:
        b=m.getbbox()
        if b is None:continue
        x,y,X,Y=b
        # Reject shots where a partially visible object is too small to label.
        if min(X-x,Y-y)<10 or (X-x)*(Y-y)<190:
            invalid+=1; continue
        boxes.append([x/W,y/H,X/W,Y/H])
    return im,boxes,weather,invalid

def cars(out,count,fold):
    dest=out/"images";dest.mkdir(exist_ok=True)
    records=[]
    for i in range(count):
        seed=SEED+100000*fold+i
        im,boxes,weather,invalid=scene(seed)
        identifier=f"synthetic_cars_f{fold}_{i+1:04}"
        file=dest/f"{identifier}.jpg"
        im.save(file,quality=91)
        records.append(dict(fold=fold,id=identifier,file=file.relative_to(out).as_posix(),boxes_json=json.dumps(boxes,separators=(",",":")),
                            method="generation",source_group=f"procedural_v1_{weather}",parent_id="",accepted=0,
                            generator="procedural_road_v1",seed=seed,technical_candidate=int(bool(boxes) and invalid==0),
                            reason="tiny_partial_car" if invalid else "" if boxes else "no_box"))
    write(out/"cars_candidates.csv",records)
    return records

def audit(sms_rows,cars_rows,out):
    from prepare_training import template
    real=set()
    for f,col in ((ROOT/"work/december/training/sms_original.csv","text"),(ROOT/"data/interim/sms_enrichment/sms_enrichment_manifest.csv","text")):
        if f.is_file():
            with f.open(encoding="utf-8-sig",newline="") as h:
                real.update(template(r[col]) for r in csv.DictReader(h))
    seen=set(); accepted=0
    for r in sms_rows:
        key=template(r["text"])
        r["technical_candidate"]=int(bool(key) and key not in seen and key not in real)
        seen.add(key);accepted+=r["technical_candidate"]
    write(out/"sms_candidates.csv",sms_rows)
    hashes=set()
    for r in cars_rows:
        f=out/r["file"]
        with Image.open(f) as im: im.verify()
        h=hashlib.sha256(f.read_bytes()).digest()
        if h in hashes:r["technical_candidate"]=0;r["reason"]="sha256_duplicate"
        hashes.add(h)
        for x,y,X,Y in json.loads(r["boxes_json"]):
            if not (0<=x<X<=1 and 0<=y<Y<=1):raise ValueError(r["id"])
    write(out/"cars_candidates.csv",cars_rows)
    s=dict(sms_generated=len(sms_rows),sms_technical_candidates=accepted,cars_generated=len(cars_rows),
           cars_technical_candidates=sum(r["technical_candidate"] for r in cars_rows),
           cars_candidate_boxes=sum(len(json.loads(r["boxes_json"])) for r in cars_rows if r["technical_candidate"]),
           accepted_for_training=0,augmentation_share=0,real_sms_templates_checked=len(real),scope="local_procedural_pilot")
    (out/"summary.json").write_text(json.dumps(s,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(s))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT/"local_pilot")
    p.add_argument("--sms-per-class",type=int,default=20)
    p.add_argument("--cars",type=int,default=48)
    p.add_argument("--fold",type=int,choices=range(1,6),default=1)
    a=p.parse_args()
    if min(a.sms_per_class,a.cars)<1:p.error("Положительные объёмы обязательны")
    a.out.mkdir(parents=True,exist_ok=True)
    if (a.out/"summary.json").exists():p.error("Укажите другой --out, чтобы не затереть решения о приёмке")
    audit(sms(a.out,a.sms_per_class,a.fold),cars(a.out,a.cars,a.fold),a.out)

if __name__=="__main__":
    main()
