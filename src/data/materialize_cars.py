"""Download selected Open Images pictures and prepare a YOLO input for one fold."""
import sys as _s, pathlib as _p; _s.path[:0] = [str(_d) for _d in _p.Path(__file__).resolve().parent.parent.iterdir() if _d.is_dir() and not _d.name.startswith('_')]
import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import urllib.request
from pathlib import Path
import pandas as pd
from PIL import Image
from prepare_training import ROOT

def get(url, dest):
    if not dest.is_file():
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url,timeout=25) as f:
                    data=f.read(40_000_001)
                if len(data)>40_000_000: raise ValueError("too large")
                temp=dest.with_suffix(".part")
                temp.write_bytes(data)
                with Image.open(temp) as im: im.verify()
                temp.replace(dest)
                break
            except (OSError,ValueError):
                if attempt==2: raise
    with Image.open(dest) as im: im.verify()
    return dest

def yolo_format(rows):
    lines=[]
    for x1,y1,x2,y2 in rows:
        assert 0<=x1<x2<=1 and 0<=y1<y2<=1
        lines.append(f"0 {(x1+x2)/2:.7f} {(y1+y2)/2:.7f} {x2-x1:.7f} {y2-y1:.7f}\n")
    return "".join(lines)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fold",type=int,choices=range(1,6),default=1)
    p.add_argument("--mode",choices=("smoke","small","full"),default="smoke")
    p.add_argument("--add-pilot","--add-real",dest="add_pilot",action="store_true",help="Добавить проверенное реальное пополнение в train")
    p.add_argument("--synthetic",type=Path,help="Манифест принятых/отклонённых синтетических кадров")
    p.add_argument("--synthetic-count",type=int,help="Объём малого S; по умолчанию равен кадрам H")
    p.add_argument("--shared-generated",action="store_true",help="Использовать принятые генерации без исходников во всех фолдах")
    p.add_argument("--reference-count",action="store_true",help="Взять S ровно по числу кадров H")
    p.add_argument("--prepared",type=Path,default=ROOT/"work/december/training")
    p.add_argument("--out",type=Path)
    p.add_argument("--cache",type=Path,help="Общий каталог скачанных кадров Open Images")
    a=p.parse_args()
    if a.shared_generated and a.synthetic is None:
        p.error("--shared-generated требует --synthetic")
    if a.reference_count and (a.mode!="small" or a.synthetic is None):
        p.error("--reference-count требует малый вариант с синтетикой")
    base=a.prepared
    tag = ("_H" if a.add_pilot else "") + ("_S_eq" if a.reference_count else "_S" if a.synthetic else "")
    out = (a.out or base/f"yolo_{a.mode}_fold{a.fold}{tag}").resolve()
    if (out/"dataset.yaml").exists():
        p.error(f"Уже собрано {out}; укажите новый --out")
    cache=a.cache or base/"cars_openimages_cache"
    cache.mkdir(parents=True,exist_ok=True)
    split=pd.read_csv(base/"cars_folds.csv",dtype={"id":str})
    split=split[split.fold.eq(a.fold)]
    if a.mode=="small": split=split[(split.role!="train") | split.small_train.eq(1)]
    if a.mode=="smoke":
        split=split.groupby("role",group_keys=False).head(3).copy()
    index=pd.read_csv(base/"cars_openimages_index.csv",dtype={"ImageID":str}).set_index("ImageID")
    boxes=pd.read_csv(base/"cars_openimages_boxes.csv",dtype={"ImageID":str})
    by={i:list(g[["XMin","YMin","XMax","YMax"]].itertuples(index=False,name=None)) for i,g in boxes.groupby("ImageID")}
    errors=[]
    def download(i):return get(index.at[i,"download_url"],cache/f"{i}.jpg")
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures={pool.submit(download,i):i for i in split.id}
        for f in concurrent.futures.as_completed(futures):
            try: f.result()
            except Exception as e: errors.append((futures[f],str(e)))
    failure_log=out/"download_errors.csv"
    if errors:
        out.mkdir(parents=True,exist_ok=True)
        pd.DataFrame(errors,columns=["id","error"]).to_csv(failure_log,index=False)
        raise SystemExit(f"Не загрузилось {len(errors)}; повторите ту же команду, кэш сохранён.")
    if failure_log.exists():
        failure_log.unlink()

    def materialize(i, role, file, rows):
        image=out/f"images/{role}/{i}.jpg"; label=out/f"labels/{role}/{i}.txt"
        for p in (image,label): p.parent.mkdir(parents=True,exist_ok=True)
        if not image.exists():
            # Large factorial runs share the same immutable originals.
            tmp=image.with_suffix(".part")
            tmp.unlink(missing_ok=True)
            try:
                os.link(file,tmp)
            except OSError:
                shutil.copyfile(file,tmp)
            tmp.replace(image)
        label.write_text(yolo_format(rows),encoding="ascii")
    for row in split.itertuples():
        materialize(row.id,row.role,cache/f"{row.id}.jpg",by[row.id])
    m=pd.read_csv(base/"cars_verified_images.csv")
    if a.add_pilot:
        gold=pd.read_csv(base/"cars_verified_boxes.csv")
        cols=["x_min","y_min","x_max","y_max"]
        for row in m.itertuples():
            materialize(row.id,"train",ROOT/"data/processed/images_new_v1"/row.file_name,
                        gold[gold.image_id.eq(row.id)][cols].itertuples(index=False,name=None))
    if a.synthetic:
        sdata=pd.read_csv(a.synthetic, dtype={"id":str,"parent_id":str},keep_default_na=False)
        required={"fold","id","file","boxes_json","method","source_group","parent_id","accepted"}
        if not required<=set(sdata): p.error(f"Манифест синтетики: нет {sorted(required-set(sdata))}")
        sdata=sdata[sdata.accepted.eq(1)].copy()
        if a.shared_generated:
            if not (sdata.method.eq("generation") & sdata.parent_id.eq("")).all():
                p.error("Общая партия допускает только генерации без исходного фото")
        else:
            sdata=sdata[sdata.fold.eq(a.fold)]
        if (sdata.empty or sdata.id.duplicated().any() or not sdata.id.str.fullmatch(r"synthetic_[A-Za-z0-9_-]+").all()
                or not sdata.method.isin(["augmentation","generation"]).all() or sdata.source_group.str.strip().eq("").any()):
            p.error("Проверьте ID synthetic_*, метод и группу происхождения; список принятой синтетики пуст или некорректен")
        if sdata.loc[sdata.method.eq("augmentation"),"parent_id"].eq("").any():
            p.error("Для аугментации обязателен ID исходника из train")
        train_ids=set(split.loc[split.role.eq("train"),"id"])
        held_out=set(split.loc[~split.role.eq("train"),"id"])
        if set(sdata.parent_id)&held_out: p.error("В синтетике есть источники из валидации/теста")
        if a.mode=="full" and set(sdata.parent_id)-{""}-train_ids:
            p.error("Источник синтетики не найден в train")
        if sdata.method.eq("augmentation").mean()>.25:
            p.error("Доля аугментаций превышает 25%")
        if a.mode!="full":
            sdata=sdata[sdata.parent_id.eq("") | sdata.parent_id.isin(train_ids)]
            size=len(m) if a.reference_count or a.synthetic_count is None else a.synthetic_count
            if size<=0: p.error("Объём малого S должен быть положительным")
            aug=sdata[sdata.method.eq("augmentation")].sample(frac=1,random_state=42+a.fold)
            gen=sdata[sdata.method.eq("generation")].sample(frac=1,random_state=52+a.fold)
            k=min(len(aug),size//4,round(size*len(aug)/max(1,len(sdata))))
            k=max(k,size-len(gen))
            if k>min(size//4,len(aug)): p.error("Не хватает принятой синтетики для малого эксперимента")
            sdata=pd.concat([gen.iloc[:size-k],aug.iloc[:k]])
        directory=a.synthetic.resolve().parent
        def fingerprint(file):
            with Image.open(file) as im:
                return hashlib.sha256(im.convert("RGB").resize((96,96),Image.Resampling.BOX).tobytes()).digest()
        used={fingerprint(cache/f"{i}.jpg") for i in split.id}
        used.update(fingerprint(ROOT/"data/processed/images_new_v1"/x) for x in m.file_name)
        for row in sdata.itertuples():
            image=(directory/row.file).resolve()
            if not image.is_relative_to(directory): p.error("Синтетическое фото должно быть рядом с манифестом")
            value=fingerprint(image)
            if value in used: p.error(f"Повтор изображения: {row.id}")
            used.add(value)
            packed=json.loads(row.boxes_json)
            if not isinstance(packed,list): p.error(f"{row.id}: boxes_json должен содержать список рамок")
            # Формат label-файла проверяет границы каждой из рамок.
            with Image.open(image) as im:
                if im.format!="JPEG": p.error(f"{row.id}: требуется JPEG")
            materialize(row.id,"train",image,packed)
    actual_counts={role:sum(1 for _ in (out/"images"/role).glob("*.jpg")) for role in ("train","validation","test")}
    report=dict(fold=a.fold,mode=a.mode,original=split.role.value_counts().to_dict(),
                enrichment={"human_train":len(m) if a.add_pilot else 0,
                            "synthetic_train":len(sdata) if a.synthetic else 0},
                materialized=actual_counts)
    if actual_counts["train"]!=report["original"]["train"]+sum(report["enrichment"].values()):
        raise RuntimeError("Число файлов train не совпадает с планом")
    (out/"manifest_summary.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    s=("path: "+str(out).replace("\\","/")+"\ntrain: images/train\nval: images/validation\ntest: images/test\n"
       "names:\n  0: Car\n")
    (out/"dataset.yaml").write_text(s,encoding="utf-8")
    print(out/"dataset.yaml",actual_counts)

if __name__=="__main__":
    main()
