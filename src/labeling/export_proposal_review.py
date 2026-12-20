"""Export real dashboard decisions as assistant-assisted review, never as A/B agreement."""
import sys as _s, pathlib as _p; _s.path[:0] = [str(_d) for _d in _p.Path(__file__).resolve().parent.parent.iterdir() if _d.is_dir() and not _d.name.startswith('_')]
import argparse
import json
from pathlib import Path
from prepare_scibox import (ROOT, car_sources, car_data, sms_result, box_result,
                            annotations, choice, write_json, write_csv, validate_file, rows)
from refine_car_attributes import attr_region

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"work/december/reviewed")
    p.add_argument("--image-base-url")
    p.add_argument("--decisions", type=Path, default=ROOT/"work/december/review/human_review_decisions.json",
                   help="Файл сохранённых решений или снимок, использованный для сборки обучения")
    a=p.parse_args()
    source,urls=car_sources()
    d=json.loads(a.decisions.read_text(encoding="utf-8"))
    tasks={r["id"]:r for r in rows(ROOT/"labeling/label_studio/import_sms_main.csv")}
    groups=("sms_main","cars_repeat","cars_main_remaining")
    expected={g:set(tasks) if g=="sms_main" else {i for i,(_,group) in urls.items() if "cars_"+group==g} for g in groups}
    files={g:[] for g in groups}; counts={}
    for i,entry in d.items():
        g=entry["stage"]
        if i not in expected[g] or entry["provenance"]!="human_review_of_machine_proposal": raise ValueError(f"{i}: происхождение или этап")
        if g=="sms_main":
            datum=tasks[i]; result=sms_result(entry["label"],entry["subtype"])
        else:
            datum=car_data(i,urls,source,a.image_base_url)
            dims=int(source[i]["saved_w"]),int(source[i]["saved_h"])
            result=[]
            for n,q in enumerate(entry["boxes"]):
                rb=box_result(dict(x_min=q["x"],y_min=q["y"],x_max=min(1.,q["x"]+q["w"]),y_max=min(1.,q["y"]+q["h"])),dims,f"{i}_{n}")
                result.append(rb)
                if q["attrs"]: result.append(attr_region(rb,q["attrs"]))
            if entry.get("uncertain"):
                result.append(choice("uncertain","image","uncertain"))
            if entry["note"]:
                result.append({"id":"comment","from_name":"comment","to_name":"image","type":"textarea",
                               "value":{"text":[entry["note"]]}})
        files[g].append(annotations(datum,result))
    sms_review=[{"id":i,"text":tasks[i]["text"],"label":entry["label"],"subtype":entry["subtype"],
                 "provenance":entry["provenance"],"reviewed_at":entry["reviewed_at"]}
                for i,entry in d.items() if entry["stage"]=="sms_main"]
    if sms_review:
        write_csv(a.out/"sms_reviewed.csv",sms_review,list(sms_review[0]))
    for g,tt in files.items():
        counts[g]={"reviewed":len(tt),"expected":len(expected[g])}
        if tt:
            path=a.out/f"{g}_human_review_of_predictions.json"; write_json(path,tt); validate_file(path)
    write_json(a.out/"status.json",counts)
    print(json.dumps(counts))

if __name__=="__main__":
    main()
