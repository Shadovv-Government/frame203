"""YOLO26n: предложения рамок Cars, отдельно от ручных аннотаций."""
import sys as _s, pathlib as _p; _s.path[:0] = [str(_d) for _d in _p.Path(__file__).resolve().parent.parent.iterdir() if _d.is_dir() and not _d.name.startswith('_')]
import argparse
import json
from pathlib import Path
import cv2
import ultralytics
from ultralytics import YOLO
from prepare_scibox import (ROOT, DATA, car_sources, car_data, box_result, predict,
                            write_json, write_csv, validate_file, choice)

def overlap(a,b):
    keys=("x_min","y_min","x_max","y_max")
    x,y,X,Y=[a[k] for k in keys]; u,v,U,V=[b[k] for k in keys]
    area=max(0,min(X,U)-max(x,u))*max(0,min(Y,V)-max(y,v))
    return area/((X-x)*(Y-y)+(U-u)*(V-v)-area)

def infer(model, path, imgsz, conf):
    image=cv2.imread(str(path))
    if image is None:
        # Windows OpenCV may not accept non-ASCII paths.
        import numpy as np
        image=cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
    h,w=image.shape[:2]
    all_boxes=[]
    crops=[(0,0,w,h)]
    # Дополнительные окна для мелких автомобилей и тесных сцен.
    if min(w,h)>=380:
        crops += [(x,y,min(w,x+round(.67*w)),min(h,y+round(.67*h)))
                  for x in (0,round(.33*w)) for y in (0,round(.33*h))]
    for n,(x,y,X,Y) in enumerate(crops):
        p=model.predict(image[y:Y,x:X],imgsz=imgsz,conf=conf,device="cpu",verbose=False)
        for q in p:
            for region in q.boxes:
                if q.names[int(region.cls.item())].lower()!="car":
                    continue
                a,b,c,d=region.xyxy[0].tolist()
                if n and ((x>0 and a<=2) or (y>0 and b<=2) or (X<w and c>=X-x-2) or (Y<h and d>=Y-y-2)):
                    continue
                a,b,c,d=max(0,x+a),max(0,y+b),min(w,x+c),min(h,y+d)
                if min(c-a,d-b)<10: continue
                all_boxes.append(dict(zip(("x_min","y_min","x_max","y_max","score"),(a/w,b/h,c/w,d/h,region.conf.item()))))
    kept=[]
    for box in sorted(all_boxes,key=lambda x:-x["score"]):
        if not any(overlap(box,q)>=.55 for q in kept): kept.append(box)
    return kept,(w,h)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",required=True,type=Path)
    p.add_argument("--out",type=Path,default=ROOT/"work/december")
    p.add_argument("--image-base-url",type=str)
    p.add_argument("--imgsz",type=int,default=960)
    p.add_argument("--conf",type=float,default=.15)
    a=p.parse_args()
    model=YOLO(str(a.weights)); source,urls=car_sources(); tasks={}; records=[]; boxes=[]
    for i,(_,group) in sorted(urls.items()):
        if group=="pilot": continue
        fname=source[i]["file_name"]
        result,dims=infer(model,DATA/"processed/images_new_v1"/fname,a.imgsz,a.conf)
        regions=[box_result(q,dims,f"{i}_{n}") for n,q in enumerate(result)]
        priority=not result or len(result)>9 or any(q["score"]<.4 for q in result)
        for reg, q in zip(regions,result):
            reg["score"]=q["score"]
            boxes.append({"image_id":i,**q,"provenance":"yolo_prelabel_unreviewed"})
        if priority: regions.append(choice("uncertain","image","uncertain"))
        if priority:
            regions.append({"id":"comment","from_name":"comment","to_name":"image","type":"textarea",
                            "value":{"text":["Предразметка: проверить пропуски, мелкие рамки и подклассы Car."]}})
        data=car_data(i,urls,source,a.image_base_url)
        task=predict(data,regions,f"{a.weights.stem}:{ultralytics.__version__}:img{a.imgsz}")
        tasks.setdefault(group,[]).append(task)
        records.append(dict(image_id=i,file_name=fname,stage=group,predicted_boxes=len(result),
                            review_priority="high" if priority else "normal",
                            review_reason="Проверить все рамки, атрибуты и неразмеченные машины",
                            human_confirmed=""))
        print(i,group,len(result),flush=True)
    for group, items in tasks.items():
        path=a.out/f"prelabels/cars_{group}_predictions.json"; write_json(path,items); validate_file(path)
    write_csv(a.out/"review/cars_queue.csv", sorted(records,key=lambda q:(q["review_priority"]!="high",q["image_id"])),list(records[0]))
    fields=["image_id","x_min","y_min","x_max","y_max","score","provenance"]
    write_csv(a.out/"review/cars_predicted_boxes.csv",boxes,fields)
    import hashlib
    write_json(a.out/"cars_model.json",{"model":a.weights.name,"ultralytics":ultralytics.__version__,"imgsz":a.imgsz,
                                      "score_floor":a.conf,"tasks":len(records),"boxes":len(boxes),
                                      "weights_sha256":hashlib.sha256(a.weights.read_bytes()).hexdigest(),
                                      "images_without_predictions":sum(x["predicted_boxes"]==0 for x in records)})
    assert len(records)==24 and len(tasks["repeat"])==10 and len(tasks["main_remaining"])==14

if __name__=="__main__":
    main()
