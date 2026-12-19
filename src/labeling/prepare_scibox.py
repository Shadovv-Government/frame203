"""Предразметка и перенос пилота. Машинные результаты хранятся как predictions."""
import sys as _s, pathlib as _p; _s.path[:0] = [str(_d) for _d in _p.Path(__file__).resolve().parent.parent.iterdir() if _d.is_dir() and not _d.name.startswith('_')]
import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from urllib.parse import quote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "labeling/exports/pilot"
TASKS = ROOT / "labeling/label_studio"
DATA = ROOT / "data"
ATTRS = ("occluded", "truncated", "group_of", "depiction", "inside")

# Решения по тексту по дереву v1.2. Записаны явно для воспроизводимости.
SMS = {
    "smishing": "0077 0020 0132 0143 0134 0061 0026 0095 0118 0114 0008 0099 0003 0047",
    "fraud": "0024 0094 0112 0092",
    "prize": "0010 0004 0137",
    "premium": "0070 0121 0055",
    "promo": "0128 0027 0046 0043 0147 0052 0028 0005 0087 0017 0041 0096 0139 0126 0073 0127 0051 0116 0080 0042 0141 0131 0150",
    "ham": "0019 0079 0032 0083 0111 0056 0030 0146 0016 0066 0033 0011 0082 0110 0097 0001 0029 0040 0063 0054 0078 0115 0044 0084 0136 0090 0009 0120 0018 0039 0007 0101 0062 0148 0060 0091 0108 0125 0145 0130 0038 0053 0122",
}
REVIEW = {
    "0011": "N6: напоминание о платеже; проверить границу с N2.",
    "0040": "N7: обрывок без контекста и надёжной адресации.",
    "0084": "N7: просьба связаться, цель из обрывка неясна.",
    "0091": "N7: возможно, внутренняя рассылка агентам.",
    "0108": "N6: системное уведомление и инструкция, проверить границу с N5.",
    "0128": "N4/N5: приглашение к звонку; тариф в тексте не указан.",
    "0055": "N4: premium по явному примеру в §7.2; тариф в тексте отсутствует.",
    "0028": "N2/N5: завершение регистрации по ссылке, контекст неясен.",
    "0087": "N2/N5: подтверждение обновления по ссылке, контекст неясен.",
    "0094": "N2/N3: выигрыш и запрос связаться по e-mail.",
    "0112": "N2/N3: выигрыш и внешние контакты для получения.",
    "0070": "N4: цена звонка указана, проверить необычную формулировку.",
    "0004": "N3/N5: предлагается игра с призами, прямого выигрыша нет.",
    "0073": "N2/N5: предложение услуги компенсации через SMS.",
}

def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

def write_csv(path, records, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

def choice(name, obj, value):
    return {"id":name,"from_name":name,"to_name":obj,"type":"choices","value":{"choices":[value]}}

def sms_result(label, subtype="", comment=""):
    result = [choice("label","text",label)]
    if label == "spam":
        result.append(choice("subtype","text",subtype))
    if comment:
        result.extend([choice("uncertain","text","uncertain"),
                       {"id":"comment","from_name":"comment","to_name":"text","type":"textarea","value":{"text":[comment]}}])
    return result

def box_result(box, dims, region):
    (w,h) = dims
    x1,y1,x2,y2 = (float(box[k]) for k in ("x_min","y_min","x_max","y_max"))
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        raise ValueError(f"{region}: рамка вне границ")
    v = {"x":100*x1,"y":100*y1,"width":100*(x2-x1),"height":100*(y2-y1),
         "rotation":0,"rectanglelabels":["Car"]}
    return {"id":region,"from_name":"box","to_name":"image","type":"rectanglelabels",
            "image_rotation":0,"original_width":w,"original_height":h,"value":v}

def predict(data, result, version):
    return {"data":data, "predictions":[{"model_version":version,"result":result}]}

def annotations(data, result):
    return {"data":data, "annotations":[{"result":result,"was_cancelled":False}]}

def sms_prepare(out):
    def keyed(groups):
        a=[("sms_new_"+i,l) for l,ids in groups.items() for i in ids.split()]
        assert len(a)==len(dict(a))
        return dict(a)
    label=keyed(SMS)
    manifest=rows(DATA/"interim/sms_enrichment/sms_enrichment_manifest.csv")
    main=rows(TASKS/"import_sms_main.csv")
    assert set(label)=={r["id"] for r in main}, (set(label)^{r["id"] for r in main})
    by_id={m["id"]:m for m in manifest}
    records=[]; result=[]
    for row in main:
        i=row["id"]; decision=label[i]; lab="ham" if decision=="ham" else "spam"
        sub="" if lab=="ham" else decision
        reason=REVIEW.get(i[-4:],"")
        if by_id[i]["label_src"] != lab and not reason:
            reason="Предложение расходится с классом источника; сверить по codebook."
        result.append(predict(row,sms_result(lab,sub,reason),"assistant_codebook_v1.2"))
        records.append(dict(id=i,label=lab,subtype=sub,review_priority="high" if reason else "normal",
                            review_reason=reason,provenance="machine_proposal",human_confirmed=""))
    write_json(out/"prelabels/sms_main_predictions.json",result)
    write_csv(out/"review/sms_queue.csv", sorted(records,key=lambda q:(q["review_priority"]!="high",q["id"])), list(records[0]))
    return {"tasks":len(records),"labels":dict(Counter(r["label"] for r in records)),
            "subtypes":dict(Counter(r["subtype"] for r in records if r["subtype"])),
            "priority_review":sum(r["review_priority"]=="high" for r in records)}

def car_sources():
    manifest={r["id"]:r for r in rows(DATA/"interim/car_enrichment/car_enrichment_manifest.csv")
              if r["keep"].lower() in {"true","1"}}
    urls={}
    for group in ("pilot","repeat","main_remaining"):
        for t in rows(TASKS/f"import_images_{group}.csv"):
            if t["id"] in urls: raise ValueError("ID в нескольких этапах")
            urls[t["id"]]=(t["image"],group)
    assert set(urls)==set(manifest) and len(urls)==54
    return manifest,urls

def car_data(i, urls, source, base):
    image = ("/data/local-files/?d=images/"+quote(source[i]["file_name"]) if base=="local"
             else urls[i][0] if not base else base.rstrip("/")+"/"+quote(source[i]["file_name"]))
    return {"id":i,"image":image}

def human_prepare(out, base):
    source,urls=car_sources()
    totals={}
    for modality in ("sms","cars"):
        gold_path=DATA/f"annotations/{modality}_gold_pilot.csv"
        gold=rows(gold_path); totals[modality]={}
        for who in ("A","B"):
            tasks=json.loads((PILOT/f"{who}_{modality}.json").read_text(encoding="utf-8"))
            result=[]
            for t in tasks:
                a=max((a for a in t["annotations"] if not a.get("was_cancelled")),
                      key=lambda x:x.get("updated_at") or x.get("created_at") or "")
                d=t["data"] if modality=="sms" else car_data(t["data"]["id"],urls,source,base)
                result.append(annotations(d,a["result"]))
            write_json(out/f"human_pilot/{who}_{modality}.json",result)
            totals[modality][who]=len(result)
        if modality=="sms":
            result=[annotations({"id":r["id"],"text":r["text"]},sms_result(r["label"],r["subtype"])) for r in gold]
        else:
            result=[]; expected={i for i,(_,group) in urls.items() if group=="pilot"}
            assert {g["image_id"] for g in gold} <= expected
            for i in sorted(expected):
                size=(int(source[i]["saved_w"]),int(source[i]["saved_h"]))
                regions=[]
                for idx,g in enumerate(g for g in gold if g["image_id"]==i):
                    region=f"{i}_{idx}"
                    regions.append(box_result(g,size,region))
                    choices=[name for name in ATTRS if g[name] in {"1","1.0"}]
                    if choices:
                        box = regions[-1]
                        dims = {k: box[k] for k in ("original_width", "original_height", "image_rotation")}
                        geometry = {k: box["value"][k] for k in ("x", "y", "width", "height", "rotation")}
                        regions.append({"id":region,"from_name":"attrs","to_name":"image","type":"choices",
                                        **dims,"value":{**geometry,"choices":choices}})
                result.append(annotations(car_data(i,urls,source,base),regions))
        write_json(out/f"human_pilot/gold_{modality}.json",result)
        totals[modality]["gold_tasks"]=len(result)
        if modality=="cars": totals[modality]["gold_boxes"]=len(gold)
    return totals

def validate_file(path):
    tasks=json.loads(path.read_text(encoding="utf-8"))
    seen=set()
    for task in tasks:
        assert set(task) in ({"data","annotations"},{"data","predictions"}), path
        d=task["data"]
        i=d["id"]
        assert i not in seen and re.fullmatch(r"(img|sms)_new_\d{4}",i), i
        seen.add(i)
        bundles=task.get("annotations",task.get("predictions"))
        assert len(bundles)==1 and "completed_by" not in bundles[0] and "lead_time" not in bundles[0]
        result=bundles[0]["result"]
        if "image" in d:
            url=urlsplit(d["image"])
            hosted = url.scheme in {"http","https"} and url.netloc and url.hostname not in {"localhost","127.0.0.1"}
            local = url.path=="/data/local-files/" and re.fullmatch(r"d=images/car_new_\d{4}\.jpg",url.query)
            assert hosted or local, d["image"]
            for b in (v for v in result if v["type"]=="rectanglelabels"):
                v=b["value"]; assert v["rectanglelabels"]==["Car"] and b["from_name"]=="box"
                x,y,w,h=[float(v[k]) for k in ("x","y","width","height")]
                assert x>=-0.01 and y>=-0.01 and w>0 and h>0 and x+w<=100.01 and y+h<=100.01, (i,v)
            assert all(a["id"] in {b["id"] for b in result if b["type"]=="rectanglelabels"} for a in result if a["from_name"]=="attrs")
        else:
            choices={v["from_name"]:v["value"]["choices"][0] for v in result if v["type"]=="choices"}
            assert choices["label"] in ("ham","spam")
            if choices["label"]=="spam": assert choices["subtype"] in ("smishing","fraud","prize","premium","promo")
    return len(tasks)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"work/december")
    parser.add_argument("--image-base-url",help="HTTPS-каталог с файлами car_new_*.jpg; local для локального Label Studio")
    a=parser.parse_args()
    base=a.image_base_url
    if base and base!="local" and (urlsplit(base).scheme!="https" or not urlsplit(base).netloc or urlsplit(base).query or urlsplit(base).fragment):
        parser.error("--image-base-url: HTTPS URL каталога, без query и fragment")
    meta={"sms_machine":sms_prepare(a.out),"pilot":human_prepare(a.out,base)}
    for f in (a.out/"human_pilot").glob("*.json"): validate_file(f)
    validate_file(a.out/"prelabels/sms_main_predictions.json")
    write_json(a.out/"annotation_summary.json",meta)
    print(json.dumps(meta,ensure_ascii=False))

if __name__=="__main__":
    main()
