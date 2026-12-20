"""Create portable files for review and SciBox without exposing the original exports' accounts."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
from prepare_scibox import ROOT, car_sources, car_data, write_json, validate_file, rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=ROOT/"work/december")
    a=p.parse_args()
    base=a.out
    manifest,urls=car_sources()
    total_boxes=0
    paths=[]
    for group,n in (("human_pilot",6),("prelabels",3),("reviewed",None)):
        found=sorted((base/group).glob("*.json"))
        if group=="reviewed":
            found=[p for p in found if p.name.endswith("_human_review_of_predictions.json")]
        if n is not None and len(found)!=n:
            p.error(f"{group}: нужно {n} файлов JSON, найдено {len(found)}")
        for path in found:
            tasks=json.loads(path.read_text(encoding="utf-8"))
            count=validate_file(path)
            if group=="prelabels" and path.name.startswith("cars_"):
                total_boxes+=sum(r["type"]=="rectanglelabels" for t in tasks for r in t["predictions"][0]["result"])
            if "image" in tasks[0]["data"]:
                for t in tasks:
                    t["data"]=car_data(t["data"]["id"],urls,manifest,"local")
                local=base/"local_label_studio"/group/path.name
                write_json(local,tasks)
                assert validate_file(local)==count
                paths.append((local,local.relative_to(base).as_posix()))
            paths.append((path,path.relative_to(base).as_posix()))
    assert total_boxes==json.loads((base/"cars_model.json").read_text(encoding="utf-8"))["boxes"]
    for i,m in sorted(manifest.items()):
        source=ROOT/"data/processed/images_new_v1"/m["file_name"]
        assert hashlib.sha256(source.read_bytes()).hexdigest()==m["sha256"],i
        target=base/"images"/source.name
        target.parent.mkdir(exist_ok=True)
        if not target.is_file() or source.read_bytes()!=target.read_bytes():
            shutil.copyfile(source,target)
        paths.append((target,f"images/{source.name}"))
    for name in ("config_sms.xml","config_cars.xml"):
        paths.append((ROOT/"labeling/label_studio"/name,f"configs/{name}"))
    paths.append((ROOT/"labeling/label_studio/import_images_repeat.csv","independent_repeat/cars_repeat.csv"))
    paths.append((ROOT/"docs/_archive/08_december_preparation.md","READ_FIRST.md"))
    paths.append((ROOT/"docs/_archive/03_codebook_v1.2.pdf","codebook_v1.2.pdf"))
    for file in ("annotation_summary.json","cars_model.json"):
        paths.append((base/file,file))
    training=base/"training_from_scratch"
    if not (training/"summary.json").is_file():
        training=base/"training"
    for file in ("summary.json","sms_diagnostic.csv","sms_experiments.csv","sms_experiments_summary.csv",
                 "sms_folds.csv","cars_folds.csv","cars_verified_images.csv",
                 "cars_verified_boxes.csv","cars_excluded_from_training.csv","cars_cross_source_check.json","cars_readiness.json"):
        if (training/file).is_file():
            paths.append((training/file,"training/"+file))
    for file in sorted((base/"review").glob("*.csv")):
        if file.name == "cars_predicted_boxes.csv":
            paths.append((file,"review/cars_initial_detector_boxes.csv"))
        else:
            paths.append((file,file.relative_to(base).as_posix()))
    reviewed_status=base/"reviewed/status.json"
    if reviewed_status.is_file():
        paths.append((reviewed_status,"reviewed/status.json"))
    attr_summary=base/"review/cars_attribute_summary.json"
    if attr_summary.is_file():
        paths.append((attr_summary,attr_summary.relative_to(base).as_posix()))
    smoke=base/"training_from_scratch/runs_cuda_smoke/fold1_smoke/heldout_metrics.json"
    if smoke.is_file():
        paths.append((smoke,"training/cars_smoke_metrics.json"))
    paths.append((ROOT/"data/interim/car_enrichment/car_enrichment_manifest.csv","images/attribution.csv"))
    zpath=base/"frame203_december_review_and_scibox.zip"
    with zipfile.ZipFile(zpath,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for path,name in paths: z.write(path,name)
    with zipfile.ZipFile(zpath) as z:
        assert len(z.namelist())==len(set(z.namelist())) and z.testzip() is None
        print(f"{zpath}: {len(z.namelist())} файлов, 54 JPEG, {total_boxes} предложенных рамок")

if __name__=="__main__":
    main()
