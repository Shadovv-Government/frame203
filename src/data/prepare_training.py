"""Зафиксировать реальные фолды и собрать входы для обучения SMS и Cars."""
import sys as _s, pathlib as _p; _s.path[:0] = [str(_d) for _d in _p.Path(__file__).resolve().parent.parent.iterdir() if _d.is_dir() and not _d.name.startswith('_')]
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from annotation_sets import SMS_SUBTYPES, expected_ids

ROOT = Path(__file__).resolve().parents[2]
SEED = 42
K = 5
CAR = "/m/0k4j"
BOX_COLUMNS = ("x_min", "y_min", "x_max", "y_max")
CAR_ATTRS = ("occluded", "truncated", "group_of", "depiction", "inside")
REVIEW_PROVENANCE = "human_review_of_machine_proposal"

def template(s):
    s = re.sub(r"https?://\S+|www\.\S+|\b[a-z0-9-]+\.(?:com|net|org|io|ly|co|uk|me|info|biz|xyz|do|gl)(?:/\S*)?", " <url> ", s.lower())
    s = re.sub(r"(?<!\w)(?:\+?\d[\d\s\-()]{6,}\d)(?!\w)", " <phone> ", s)
    s = re.sub(r"\b\d+(?:[.,]\d+)?\b", " <num> ", s)
    return " ".join(re.sub(r"[^a-z<>\s]", " ", s).split())

def digest(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def write(frame, out, file):
    frame.to_csv(out / file, index=False, encoding="utf-8")

def split(frame, group, strata=None):
    outer = (StratifiedGroupKFold(K, shuffle=True, random_state=SEED).split(frame, strata, group)
             if strata is not None else GroupKFold(K, shuffle=True, random_state=SEED).split(frame, groups=group))
    for fold, (pool, test) in enumerate(outer, 1):
        inside = group.iloc[pool]
        inner = (StratifiedGroupKFold(K, shuffle=True, random_state=SEED + fold)
                  .split(pool, strata.iloc[pool], inside) if strata is not None
                  else GroupKFold(K, shuffle=True, random_state=SEED + fold).split(pool, groups=inside))
        tr, val = next(inner)
        train, val = pool[tr], pool[val]
        assert not (set(group.iloc[train]) & set(group.iloc[val])
                    or set(group.iloc[train]) & set(group.iloc[test])
                    or set(group.iloc[val]) & set(group.iloc[test]))
        if strata is not None:
            assert all(strata.iloc[idx].nunique() == strata.nunique() for idx in (train, val, test))
        yield fold, train, val, test

def approved_gold(modality, include_reviewed):
    prefix="sms" if modality=="sms" else "images"
    stages=[("pilot","pilot")]
    if include_reviewed:
        stages += [("main","main")] if modality=="sms" else [("repeat","repeat"),("main","main_remaining")]
    all_gold=[]; covered=set()
    field="id" if modality=="sms" else "image_id"
    for gold_stage, task_stage in stages:
        gold=pd.read_csv(ROOT/f"data/annotations/{modality}_gold_{gold_stage}.csv")
        expected=set(pd.read_csv(ROOT/f"labeling/label_studio/import_{prefix}_{task_stage}.csv").id)
        if gold.empty or not set(gold[field])<=expected or covered&expected:
            raise ValueError(f"{modality}/{gold_stage}: пустой gold, неверный ID или повтор этапов")
        # Ground truth comes from separately reconciled human exports, never from predictions.
        covered.update(expected)
        all_gold.append(gold.assign(provenance=f"human_{gold_stage}_gold"))
    return pd.concat(all_gold,ignore_index=True),covered

def reviewed_entries(reviewed, modality, stage):
    expected = expected_ids(modality, stage)
    dashboard_stage = {"repeat": "cars_repeat", "main": f"{modality}_main"}[stage]
    if modality == "cars" and stage == "main":
        dashboard_stage = "cars_main_remaining"
    entries = {i: row for i, row in reviewed.items() if row["stage"] == dashboard_stage}
    if set(entries) - expected:
        raise ValueError(f"{dashboard_stage}: обнаружены неизвестные ID")
    for i, row in entries.items():
        if row.get("id") != i or row.get("provenance") != REVIEW_PROVENANCE or not row.get("reviewed_at"):
            raise ValueError(f"{i}: нет сохранённого решения проверяющего")
    return entries, expected - set(entries)


def sms(out, smoke, include_reviewed, reviewed=None):
    path = ROOT / "data/raw/sms/SMSSpamCollection"
    if not path.is_file(): path = ROOT / "data/raw/uci/SMSSpamCollection"
    d = pd.read_csv(path, sep="\t", header=None, names=["label","text"], quoting=3, dtype=str)
    assert set(d.label)=={"ham","spam"}
    d = d.drop_duplicates("text").reset_index(drop=True)
    d["id"] = d.text.map(digest)
    d["group"] = d.text.map(template).map(digest)
    gold, _ = approved_gold("sms", include_reviewed)
    independent = len(gold)
    pending = set()
    if reviewed is not None:
        entries, pending = reviewed_entries(reviewed, "sms", "main")
        main = pd.read_csv(ROOT/"labeling/label_studio/import_sms_main.csv").set_index("id")
        saved = []
        for i, row in sorted(entries.items()):
            label, subtype = row["label"], row["subtype"]
            if not ((label == "ham" and subtype == "") or (label == "spam" and subtype in SMS_SUBTYPES)):
                raise ValueError(f"{i}: неверная метка или подтип")
            saved.append(dict(id=i,text=main.at[i,"text"],label=label,subtype=subtype,provenance=REVIEW_PROVENANCE))
        if saved:
            gold = pd.concat([gold, pd.DataFrame(saved)], ignore_index=True)
    if set(gold.label)!={"ham","spam"} or gold.id.duplicated().any():
        raise ValueError("Некорректный набор проверенных SMS")
    if set(gold.text.map(template)) & set(d.text.map(template)):
        raise ValueError("Реальное пополнение SMS пересекается с UCI по шаблону")
    write(gold[["id","text","label","subtype","provenance"]],out,"sms_verified_pool.csv")
    write(d,out,"sms_original.csv")
    report=[]; plan=[]
    for f,tr,va,te in split(d,d.group,d.label):
        n=min(len(tr)-1,4*len(gold))
        trsmall,_=next(StratifiedShuffleSplit(1,train_size=n,random_state=SEED+f).split(tr,d.label.iloc[tr]))
        small=set(tr[trsmall])
        for role,ix in (("train",tr),("validation",va),("test",te)):
            plan.extend({"fold":f,"id":d.at[i,"id"],"group":d.at[i,"group"],"role":role,
                         "small_train":int(i in small)} for i in ix)
        if smoke:
            for tag, include_gold in (("small_R",False),("small_R_plus_verified_real",True)):
                pool=d.iloc[sorted(small)][["text","label"]]
                if include_gold: pool=pd.concat([pool,gold[["text","label"]]],ignore_index=True)
                model=make_pipeline(TfidfVectorizer(analyzer="char",ngram_range=(3,5),min_df=2,sublinear_tf=True),
                                    LogisticRegression(max_iter=1000,class_weight="balanced",random_state=SEED))
                model.fit(pool.text,pool.label)
                report.append({"fold":f,"variant":tag,"train":len(pool),"test":len(te),
                               "macro_f1":f1_score(d.label.iloc[te],model.predict(d.text.iloc[te]),average="macro")})
    write(pd.DataFrame(plan),out,"sms_folds.csv")
    if smoke: write(pd.DataFrame(report),out,"sms_diagnostic.csv")
    return dict(source_sms_after_exact_dedup=len(d),independent_gold=independent,
                human_review_of_predictions=len(gold)-independent,used_real_enrichment=len(gold),
                pending_dashboard=len(pending),small_R=n)

def current_car_revision(stage):
    name = "repeat" if stage == "repeat" else "main_remaining"
    path = ROOT/"work/december/prelabels"/f"cars_{name}_predictions.json"
    revisions = {t["predictions"][0]["model_version"] for t in json.loads(path.read_text(encoding="utf-8"))}
    if len(revisions) != 1:
        raise ValueError(f"{name}: ожидалась единая версия предразметки")
    return revisions.pop()


def cars(out, include_reviewed, reviewed=None):
    base=ROOT/"data/raw/openimages"
    if not base.is_dir(): base=ROOT/"data/raw/oi"
    a=pd.read_csv(base/"validation-annotations-bbox.csv",dtype={"ImageID":str})
    a=a[a.LabelName.eq(CAR) & a.IsDepiction.eq(0) & a.IsGroupOf.eq(0)].copy()
    a=a[a.XMin.between(0,1)&a.XMax.between(0,1)&a.YMin.between(0,1)&a.YMax.between(0,1)
        & a.XMin.lt(a.XMax)&a.YMin.lt(a.YMax)]
    m=pd.read_csv(base/"validation-images-with-rotation.csv",dtype={"ImageID":str},keep_default_na=False)
    m=m[m.ImageID.isin(a.ImageID)].copy()
    m["duplicate_group"]=m.OriginalMD5.where(m.OriginalMD5.ne(""),m.ImageID)
    m=m.sort_values("ImageID").drop_duplicates("duplicate_group").reset_index(drop=True)
    # Группируем все фотографии известного автора; без атрибуции используем ID.
    m["group"]=m.AuthorProfileURL.where(m.AuthorProfileURL.ne(""),m.Author).str.strip()
    m["group"]=m.group.where(m.group.ne(""),m.ImageID)
    m["download_url"]="https://open-images-dataset.s3.amazonaws.com/validation/"+m.ImageID+".jpg"
    a=a[a.ImageID.isin(m.ImageID)]
    cols=["ImageID","XMin","YMin","XMax","YMax"]
    write(a[cols],out,"cars_openimages_boxes.csv")
    write(m[["ImageID","download_url","OriginalURL","License","Author","group","Rotation"]],out,"cars_openimages_index.csv")
    gold, image_ids = approved_gold("cars", include_reviewed)
    image_provenance = {i: "reconciled_human_gold" for i in image_ids}
    excluded = {i: "group_of" for i in gold.loc[gold.group_of.eq(1),"image_id"]}
    reviewed_count = 0
    pending = set()
    saved_boxes = []
    if reviewed is not None:
        for stage in ("repeat", "main"):
            entries, missing = reviewed_entries(reviewed, "cars", stage)
            pending.update(missing)
            reviewed_count += len(entries)
            if not entries:
                continue
            revision = current_car_revision(stage)
            for i, row in sorted(entries.items()):
                if row.get("attribute_revision") != revision:
                    pending.add(i)
                    continue
                boxes = row["boxes"]
                if row.get("uncertain") or any("group_of" in box["attrs"] for box in boxes):
                    excluded[i] = "uncertain" if row.get("uncertain") else "group_of"
                    continue
                if not boxes and not row.get("note", "").strip():
                    raise ValueError(f"{i}: пустой кадр без объяснения")
                image_ids.add(i)
                image_provenance[i] = REVIEW_PROVENANCE
                for box in boxes:
                    x, y, w, h = (float(box[k]) for k in ("x", "y", "w", "h"))
                    if not (0 <= x < x+w <= 1.00001 and 0 <= y < y+h <= 1.00001):
                        raise ValueError(f"{i}: рамка вне границ")
                    attrs = set(box["attrs"])
                    if attrs - set(CAR_ATTRS):
                        raise ValueError(f"{i}: неизвестный атрибут")
                    saved_boxes.append(dict(image_id=i,x_min=x,y_min=y,x_max=min(1.,x+w),y_max=min(1.,y+h),
                                            provenance=REVIEW_PROVENANCE,**{a:int(a in attrs) for a in CAR_ATTRS}))
    if saved_boxes:
        gold = pd.concat([gold, pd.DataFrame(saved_boxes)], ignore_index=True)
    image_ids -= excluded.keys()
    gold = gold[gold.image_id.isin(image_ids) & gold.depiction.eq(0)].copy()
    if not gold[list(BOX_COLUMNS)].apply(lambda col: col.between(0,1).all()).all():
        raise ValueError("Координаты согласованных рамок вне кадра")
    write(gold,out,"cars_verified_boxes.csv")
    index=pd.read_csv(ROOT/"data/interim/car_enrichment/car_enrichment_manifest.csv")
    selected = index[index.id.isin(image_ids)][["id","file_name","landing_url","license","author","sha256"]].copy()
    if set(selected.id) != image_ids or selected.id.duplicated().any():
        raise ValueError("Согласованные кадры не совпадают с манифестом")
    selected["provenance"] = selected.id.map(image_provenance)
    write(selected,out,"cars_verified_images.csv")
    write(pd.DataFrame(sorted(excluded.items()),columns=["id","reason"]),out,"cars_excluded_from_training.csv")
    plan=[]
    for f,tr,va,te in split(m,m.group):
        n=min(len(tr),4*len(image_ids))
        chosen=set(np.random.default_rng(SEED+f).choice(tr,size=n,replace=False))
        for role,ix in (("train",tr),("validation",va),("test",te)):
            plan.extend({"fold":f,"id":m.at[i,"ImageID"],"group":m.at[i,"group"],"role":role,
                         "small_train":int(i in chosen)} for i in ix)
    write(pd.DataFrame(plan),out,"cars_folds.csv")
    return {"source_car_images_candidate":len(m),"source_boxes":len(a),"human_images":len(image_ids),
            "human_training_boxes":len(gold),"small_R":n,"dashboard_decisions_saved":reviewed_count,
            "dashboard_images_used":int(selected.provenance.eq(REVIEW_PROVENANCE).sum()),
            "pending_dashboard":len(pending),"excluded_from_training":len(excluded)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"work/december/training")
    p.add_argument("--sms-smoke",action="store_true")
    sources=p.add_mutually_exclusive_group()
    sources.add_argument("--include-reviewed",action="store_true",help="Включить независимый gold всех этапов")
    sources.add_argument("--dashboard-decisions",type=Path,help="Снимок сохранённых решений после просмотра предразметки")
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    reviewed = json.loads(args.dashboard_decisions.read_text(encoding="utf-8")) if args.dashboard_decisions else None
    report={"seed":SEED,"folds":K,"sms":sms(args.out,args.sms_smoke,args.include_reviewed,reviewed),
            "cars":cars(args.out,args.include_reviewed,reviewed),
            "dashboard_snapshot":str(args.dashboard_decisions) if args.dashboard_decisions else None,
            "cars_source_images_downloaded_by_this_script":False}
    (args.out/"summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False))

if __name__=="__main__":
    main()
