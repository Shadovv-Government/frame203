"""Propose Cars attributes using the human gold pilot and visual checks of new frames."""
from __future__ import annotations

import sys as _s, pathlib as _p; _s.path[:0] = [str(_d) for _d in _p.Path(__file__).resolve().parent.parent.iterdir() if _d.is_dir() and not _d.name.startswith('_')]
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path
import shutil

from prepare_scibox import ROOT, DATA, box_result, car_sources, validate_file, write_csv, write_json, rows

PACK = ROOT / "work/december"
ATTR_REV = "pilot-attrs-v2"
STAGES = ("repeat", "main_remaining")
# One-based IDs of the original detector boxes. Photo-level visual corrections.
VIS_OCC = {
    "0005": (2, 3, 5, 6, 9, 10, 12, 14),
    "0007": (3, 4, 5, 10, 14, 16, 17, 19, 20, 21),
    "0016": (2, 4, 5, 6),
    "0024": (1, 2, 3, 4, 6, 9),
    "0025": (5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18),
    "0028": (3, 12, 15, 16, 17, 18, 19),
    "0029": (1, 3, 4, 5, 7, 8, 9),
    "0031": (4, 5, 7, 8),
    "0042": (6, 7, 14, 15, 26),
    "0047": (4, 5, 7),
    "0051": (2, 3, 4, 5, 6, 7, 8, 9, 10),
    "0057": (2, 3),
    "0058": (1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13),
    "0068": (1, 2, 4, 5, 6, 7, 8, 12, 14, 15),
    "0069": (2, 3, 4, 5, 8, 9),
    "0072": (1, 2, 3, 5, 7, 9, 12, 15),
    "0074": (1, 2, 3, 6, 7, 9, 11, 13, 14, 15, 16, 17),
    "0075": (2, 3, 4, 6),
    "0076": (3, 6, 7, 9, 10, 11, 13, 14, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28),
    "0077": (1, 3, 4, 7),
    "0079": (1, 2, 3, 4, 5, 7, 8, 9),
    "0088": (5, 7, 8, 11, 15, 17, 18),
}
VIS_CLEAR = {"0005": (1,), "0011": (1, 2, 3, 4, 6, 7), "0016": (1,), "0025": (1, 3),
             "0047": (2, 3, 6), "0051": (1,), "0058": (2, 3), "0075": (1,), "0077": (2,)}
VIS_TRUNC = {"0007": (1,), "0016": (3,), "0024": (9,), "0025": (3, 4), "0047": (1, 2, 6),
             "0058": (1, 2, 3), "0069": (2,), "0072": (1,), "0074": (3, 5),
             "0076": (1, 2, 4, 16), "0077": (1, 2)}
# Obvious false positives and redundant fragments checked against the scene.
DROP = {"0007": (31,), "0025": (2,), "0058": (6,), "0072": (4, 6, 10), "0077": (5, 6),
        "0076": (43,)}
# Aerial shot: YOLO did not return any boxes. Coordinates read from the 1024x768 JPEG.
AERIAL = [
    (294,245,319,294),(465,252,486,289),(490,248,512,287),(530,243,551,291),(560,252,582,293),
    (601,244,623,293),(629,244,649,291),(655,244,682,290),(698,249,720,288),
    (676,310,699,357),(653,315,673,362),
    (262,423,286,469),(291,423,310,460),(319,425,340,468),
    (685,422,704,469),(709,417,733,469),(743,421,764,470),(771,418,796,469),
    (285,491,310,539),(316,499,341,551),(347,496,373,542),(380,494,404,543),(409,489,432,536),
    (621,490,643,535),(729,502,755,546),(765,505,787,544),(794,498,813,540),
    (245,603,268,655),(270,609,291,652),(298,603,322,656),(324,611,343,649),(351,611,376,653),
    (380,600,405,657),(415,603,437,644),(520,600,548,653),
    (672,616,696,657),(706,608,731,659),(742,604,767,656),(777,611,802,658),
    (802,607,830,661),(840,605,870,653),(873,608,896,654),(949,603,980,649)
]
# The distant part of the vintage parking scene contains overlapping inseparable rows.
ADD_GROUP = {"0076": (192, 336, 513, 435)}

def xy(region):
    v=region["value"]
    return v["x"]/100, v["y"]/100, (v["x"]+v["width"])/100, (v["y"]+v["height"])/100

def edge(box, width, height):
    x,y,X,Y=box
    return min(x*width,y*height,(1-X)*width,(1-Y)*height)

def occluding_overlap(box, others):
    x,y,X,Y=box
    area=(X-x)*(Y-y)
    best=0.
    for a,b,A,B in others:
        # A lower visible base and comparable/larger footprint imply a foreground candidate.
        if (a,b,A,B)==box or B<Y+.13*(Y-y) or (A-a)*(B-b)<.7*area:
            continue
        inter=max(0,min(X,A)-max(x,a))*max(0,min(Y,B)-max(y,b))
        if 0<inter<area:
            best=max(best,inter/area)
    return best

def calibrate(source):
    gold=rows(DATA/"annotations/cars_gold_pilot.csv")
    geom=defaultdict(list)
    for row in gold:
        geom[row["image_id"]].append(tuple(float(row[k]) for k in ("x_min","y_min","x_max","y_max")))
    examples=[]
    for row in gold:
        iid=row["image_id"]
        w,h=(int(source[iid][k]) for k in ("saved_w","saved_h"))
        box=tuple(float(row[k]) for k in ("x_min","y_min","x_max","y_max"))
        examples.append((edge(box,w,h),occluding_overlap(box,geom[iid]),row))
    def assess(axis,values,attr,greater):
        choices=[]
        for t in values:
            pred=[r for r in examples if (r[axis]>=t if greater else r[axis]<=t)]
            tp=sum(int(r[2][attr]) for r in pred)
            choices.append((t,len(pred),tp))
        ok=[v for v in choices if v[1]>=5 and v[2]/v[1]>=.8]
        return max(ok,key=lambda v:v[2]) if ok else (None,0,0)
    # Choose a supported threshold on the pilot; these are resubstitution statistics.
    return (len(gold),dict(Counter(a for _,_,q in examples for a in ("occluded","truncated","group_of","depiction","inside") if q[a]=="1")),
            assess(0,(2,4,8),"truncated",False),
            assess(1,(.2,.25,.30,.35,.40,.45),"occluded",True))

def px_box(coords,dims,key):
    w,h=dims
    x,y,X,Y=coords
    return box_result(dict(x_min=x/w,y_min=y/h,x_max=X/w,y_max=Y/h),dims,key)

def attr_region(rect,attrs):
    # Region ID and geometry follow the actual Label Studio export, including perRegion fields.
    result={k:rect[k] for k in ("id","original_width","original_height","image_rotation")}
    result.update(from_name="attrs",to_name="image",type="choices",
                  value={k:rect["value"][k] for k in ("x","y","width","height","rotation")})
    result["value"]["choices"]=sorted(attrs)
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=PACK)
    args=parser.parse_args()
    base=args.out; source,_=car_sources()
    basedir=base/"review"/"cars_before_attr_v2"; basedir.mkdir(parents=True,exist_ok=True)
    total, gold_attrs, trunc, occ=calibrate(source)
    exactly=[]; per_frame=[]; counts=Counter(); drop_count=0; extra_count=0
    for stage in STAGES:
        file=f"cars_{stage}_predictions.json"
        path=base/"prelabels"/file
        original=basedir/file
        if not original.exists(): shutil.copy2(path,original)
        tasks=json.loads(original.read_text(encoding="utf-8"))
        for t in tasks:
            iid=t["data"]["id"]; code=iid[-4:]
            bundle=t["predictions"][0]; dims=(int(source[iid]["saved_w"]),int(source[iid]["saved_h"]))
            old=[deepcopy(x) for x in bundle["result"] if x["type"]=="rectanglelabels"]
            all_kept=[]; separate=[]
            group_area=ADD_GROUP.get(code)
            for n,rect in enumerate(old,1):
                if group_area:
                    x,y,X,Y=xy(rect);cx=(x+X)/2*dims[0];cy=(y+Y)/2*dims[1]
                    l,u,r,b=group_area
                    # Keep boundary-crossing and foreground individuals distinct.
                    if l<cx<r and u<cy<b and X*dims[0]<=r+5 and Y*dims[1]<=b+10:
                        continue
                if n in DROP.get(code,()):
                    continue
                all_kept.append((n,rect))
            drop_count+=len(old)-len(all_kept)
            if code=="0037":
                all_kept.extend((None,px_box(b,dims,f"{iid}_visual_{n}")) for n,b in enumerate(AERIAL,1))
                extra_count+=len(AERIAL)
            geom=[xy(r) for _,r in all_kept]
            if group_area:
                all_kept.append((None,px_box(group_area,dims,f"{iid}_group")))
                extra_count+=1
            by_attr=Counter()
            for n,rect in all_kept:
                attrib=set(); evidence=[]
                box=xy(rect)
                if rect["id"].endswith("_group"):
                    attrib.update(("group_of","occluded")); evidence.append("visual_inseparable_distant_rows")
                else:
                    if n in VIS_TRUNC.get(code,()) or (trunc[0] is not None and edge(box,*dims)<=trunc[0]):
                        attrib.add("truncated");evidence.append("visual_frame_crop" if n in VIS_TRUNC.get(code,()) else "pilot_frame_edge")
                    if n in VIS_OCC.get(code,()):
                        attrib.add("occluded");evidence.append("visual_foreground_obstruction")
                    elif n is not None and n not in VIS_CLEAR.get(code,()) and occ[0] is not None and occluding_overlap(box,geom)>=occ[0]:
                        attrib.add("occluded");evidence.append("pilot_foreground_overlap")
                if n is None and not rect["id"].endswith("_group"):evidence.append("visual_added_missing_box")
                by_attr.update(attrib);counts.update(attrib)
                separate.append(rect)
                if attrib:separate.append(attr_region(rect,attrib))
                exactly.append(dict(image_id=iid,region_id=rect["id"],score=rect.get("score",""),
                                    x_min=box[0],y_min=box[1],x_max=box[2],y_max=box[3],
                                    attrs="|".join(sorted(attrib)),basis="|".join(evidence),provenance="proposal_pending_human_review"))
            note=("Проверить рамки и атрибуты по codebook 8.3. Флажки — предложения; "
                  "неотмеченный атрибут не означает, что он проверен.")
            if code=="0037":note+=" Добавлены рамки различимых машин вместо пустого результата."
            if group_area:note+=" Проверьте дальнюю неразделимую группу и отдельные передние машины."
            separate.extend(({"id":"uncertain","from_name":"uncertain","to_name":"image","type":"choices","value":{"choices":["uncertain"]}},
                             {"id":"comment","from_name":"comment","to_name":"image","type":"textarea","value":{"text":[note]}}))
            bundle["result"]=separate
            bundle["model_version"]=bundle["model_version"]+"+"+ATTR_REV
            per_frame.append(dict(image_id=iid,file_name=source[iid]["file_name"],stage=stage,
                                  predicted_boxes=len(all_kept),review_priority="high",
                                  review_reason=note,human_confirmed="",**{a:by_attr[a] for a in ("occluded","truncated","group_of","depiction","inside")}))
        write_json(path,tasks)
        validate_file(path)
    write_csv(base/"review"/"cars_attributes_proposals.csv",exactly,list(exactly[0]))
    write_csv(base/"review"/"cars_queue.csv",sorted(per_frame,key=lambda x:x["image_id"]),list(per_frame[0]))
    report={"pilot_gold_boxes":total,"pilot_gold_attrs":gold_attrs,"threshold_fit_on_pilot_only":{
                "truncated_edge_px":trunc,"occluded_foreground_fraction":occ},
            "new_proposal_boxes":len(exactly),"new_proposed_attrs":{a:counts[a] for a in ("occluded","truncated","group_of","depiction","inside")},
            "photos":len(per_frame),"added_boxes":extra_count,"removed_old_proposals":drop_count,"not_human_reviewed":True}
    write_json(base/"review"/"cars_attribute_summary.json",report)
    mpath=base/"cars_model.json"
    meta=json.loads(mpath.read_text(encoding="utf-8"))
    meta.setdefault("detector_boxes_before_attr_review",meta["boxes"])
    meta.update(boxes=len(exactly),images_without_predictions=sum(r["predicted_boxes"]==0 for r in per_frame),
                attribute_proposals=report)
    write_json(mpath,meta)
    print(json.dumps(report,ensure_ascii=False))

if __name__=="__main__":
    main()
