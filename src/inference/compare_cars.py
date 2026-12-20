"""Парная проверка весов первого фолда на исходном реальном тесте."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
from predict_cars_examples import BASE, ROOT, match


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def evaluate(folder, photos, device):
    from ultralytics import YOLO
    target = ROOT / "reports" / "tables"
    target.mkdir(exist_ok=True, parents=True)
    ids = {x["id"] for x in rows(BASE / "cars_folds.csv")
           if x["fold"] == "1" and x["role"] == "test"}
    assert len(ids) == 1125
    gold = {i: [] for i in ids}
    for r in rows(BASE / "cars_openimages_boxes.csv"):
        if r["ImageID"] in gold:
            gold[r["ImageID"]].append([float(r[k]) for k in ("XMin","YMin","XMax","YMax")])
    assert sum(map(len, gold.values())) == 2243
    for sub in ("images", "labels"):
        (folder / sub / "test").mkdir(parents=True)
    images = []
    for i in sorted(ids):
        path = folder / "images/test" / f"{i}.jpg"
        shutil.copyfile(photos / path.name, path)
        images.append(str(path))
        labels = [f"0 {(x+X)/2:.7f} {(y+Y)/2:.7f} {X-x:.7f} {Y-y:.7f}" for x,y,X,Y in gold[i]]
        (folder / "labels/test" / f"{i}.txt").write_text("\n".join(labels)+"\n", encoding="ascii")
    # Только тест. Служебные поля train/val обязательны для загрузчика Ultralytics.
    data = folder / "test.yaml"
    data.write_text(json.dumps(dict(path=folder.as_posix(), train="images/test", val="images/test",
                                    test="images/test", names=["Car"])), encoding="utf-8")
    registry = rows(ROOT / "docs/artifacts_sha256.csv")
    summary, objects, frames = [], [], []
    for run in ("fold1_full_R", "fold1_full_R_S"):
        rec = next(r for r in registry if r["run"] == run and r["file"] == "best.pt")
        weights = ROOT / rec["path"]
        if hashlib.sha256(weights.read_bytes()).hexdigest() != rec["sha256"]:
            raise ValueError(f"Контрольная сумма {run} не совпадает с реестром")
        model = YOLO(str(weights))
        historical = json.loads((BASE / "runs" / run / "heldout_metrics.json").read_text())
        result = model.val(data=str(data), split="test", imgsz=640, batch=8, workers=0,
                           device=device, plots=False, verbose=False, project=str(folder), name=run)
        summary.append(dict(run=run, sha256=rec["sha256"], n_test=len(ids),
                            map50=float(result.box.map50), map50_95=float(result.box.map),
                            saved_map50=historical["mAP50"], saved_map50_95=historical["mAP50_95"]))
        details = []
        for start in range(0,len(images),16):
            for r in model.predict(images[start:start+16], imgsz=640, device=device, conf=.001, verbose=False):
                i = Path(r.path).stem
                gt = np.array(gold[i])
                scores = r.boxes.conf.cpu().numpy()
                coords = r.boxes.xyxyn.cpu().numpy()
                idx = np.argsort(-scores)
                active = idx[scores[idx] >= .25]
                tp, fp, fn, _, used = match(coords[active], gt, .50)
                for j in idx:
                    details.append([i, *coords[j], scores[j]])
                for j, (x, y, X, Y) in enumerate(gt):
                    area = (X-x)*(Y-y)
                    objects.append(dict(run=run, area="tiny" if area < .005 else "larger",
                                        count="one" if len(gt)==1 else "many", found=int(j in used)))
                frames.append(dict(run=run, id=i, gt=len(gt), tp=tp, fp=fp, fn=fn))
        assert {f["id"] for f in frames if f["run"] == run} == ids
        with (BASE / f"{run}_boxes.csv").open("w", newline="", encoding="utf-8") as stream:
            out=csv.writer(stream)
            out.writerow(["id","xmin","ymin","xmax","ymax","confidence"])
            out.writerows(details)
    slices = []
    for rec in summary:
        run = rec["run"]
        result = [r for r in frames if r["run"] == run]
        rec.update({k:sum(r[k] for r in result) for k in ["gt","tp","fp","fn"]})
        for field in ("area", "count"):
            for name in sorted({o[field] for o in objects}):
                block=[o for o in objects if o["run"]==run and o[field]==name]
                found=sum(o["found"] for o in block)
                slices.append(dict(run=run, group=name, gt=len(block), tp=found, recall=found/len(block)))
    for path, records in [(target/"cars_paired_test.csv", summary), (target/"cars_recall_slices.csv", slices),
                          (BASE/"cars_paired_frames.csv", frames)]:
        with path.open("w", encoding="utf-8", newline="") as stream:
            out=csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
            out.writeheader()
            out.writerows(records)
    print(summary, slices)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--photos", type=Path, required=True, help="Каталог тестовых JPEG первого фолда")
    p.add_argument("--device", default="0")
    args = p.parse_args()
    with tempfile.TemporaryDirectory(dir=ROOT / "work") as d:
        evaluate(Path(d).resolve(), args.photos, args.device)
