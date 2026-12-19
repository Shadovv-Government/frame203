"""Train/evaluate one prepared Cars variant with a fixed common configuration."""
import sys as _s, pathlib as _p; _s.path[:0] = [str(_d) for _d in _p.Path(__file__).resolve().parent.parent.iterdir() if _d.is_dir() and not _d.name.startswith('_')]
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
import psutil
import torch
import ultralytics
from PIL import Image, ImageFilter, ImageOps
from ultralytics.data.utils import check_det_dataset
from ultralytics.utils.torch_utils import init_seeds
from ultralytics import YOLO
from prepare_scibox import ROOT

ARCHITECTURE="yolo26n.yaml"

VARIANTS=("small_R","small_R_H","small_R_S","small_R_H_S","small_R_S_eq","full_R","full_R_S","smoke")
def evaluate_blur(model, data, dest, cfg):
    dataset = check_det_dataset(str(data), autodownload=False)
    test = Path(dataset["test"])
    labels = test.parent.parent / "labels" / test.name
    with TemporaryDirectory(prefix="cars_blur_",dir=dest) as tmp:
        temp = Path(tmp)
        images_out = temp/"images"/"test"
        labels_out = temp/"labels"/"test"
        images_out.mkdir(parents=True)
        labels_out.mkdir(parents=True)
        for file in sorted(test.glob("*.jpg")):
            with Image.open(file) as im:
                image = ImageOps.exif_transpose(im).convert("RGB")
                radius = min(image.size)*.004
                image.filter(ImageFilter.GaussianBlur(radius)).save(images_out/file.name, quality=95)
            shutil.copyfile(labels/file.with_suffix(".txt").name, labels_out/file.with_suffix(".txt").name)
        noisy = temp/"blur.yaml"
        dataset["test"] = str(images_out)
        noisy.write_text(json.dumps({key: dataset[key] for key in ("train","val","test","names")}),encoding="utf-8")
        return model.val(data=str(noisy),split="test",imgsz=cfg["imgsz"],batch=cfg["batch"],device=cfg["device"],
                         workers=0,plots=False,save_json=False,verbose=False,project=str(dest),name="blurred_test")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True,help="dataset.yaml из materialize_cars.py")
    p.add_argument("--variant",choices=VARIANTS,required=True)
    p.add_argument("--fold",type=int,choices=range(1,6),default=1)
    p.add_argument("--device",default="0")
    p.add_argument("--project",type=Path,default=ROOT/"work/december/training/runs_from_scratch")
    a=p.parse_args()
    data=a.data.resolve(strict=True)
    small_test=a.variant=="smoke"
    manifest=data.with_name("manifest_summary.json")
    if manifest.is_file() and not small_test:
        composition=json.loads(manifest.read_text(encoding="utf-8"))
        if composition["fold"]!=a.fold or not a.variant.startswith(composition["mode"]+"_"):
            p.error("Фолд или режим dataset.yaml не соответствует варианту")
        counts=composition["enrichment"]
        if bool(counts["human_train"])!=("_H" in a.variant) or bool(counts["synthetic_train"])!=("_S" in a.variant):
            p.error("Состав dataset.yaml не соответствует варианту")
    cfg=dict(epochs=1 if small_test else 30,imgsz=320 if small_test else 640,batch=2 if small_test else 8,
             seed=42+a.fold,device=a.device,workers=0,plots=False,deterministic=True,optimizer="AdamW",
             lr0=.001,patience=10,pretrained=False,amp=False,mosaic=0,mixup=0,copy_paste=0,cutmix=0,auto_augment=None,
             verbose=False)
    label=f"fold{a.fold}_{a.variant}"
    if (a.project.resolve()/label).exists(): p.error("Имя запуска занято; используйте другой --project.")
    init_seeds(cfg["seed"],deterministic=cfg["deterministic"])
    model=YOLO(ARCHITECTURE,task="detect")
    if model.ckpt or model.ckpt_path:
        raise RuntimeError("Архитектура должна загружаться без контрольных весов")
    architecture=json.dumps(model.model.yaml,sort_keys=True)
    gpu = torch.device(f"cuda:{cfg['device']}") if cfg["device"].isdigit() and torch.cuda.is_available() else None
    if gpu is not None:
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(gpu)
    process = psutil.Process()
    start=time.perf_counter()
    model.train(data=str(data),project=str(a.project.resolve()),name=label,**cfg)
    elapsed=time.perf_counter()-start
    peak_rss = getattr(process.memory_info(), "peak_wset", None)
    peak_vram = torch.cuda.max_memory_reserved(gpu) if gpu is not None else None
    dest=Path(model.trainer.save_dir)
    best=dest/"weights/best.pt"
    best_model=YOLO(str(best))
    test=best_model.val(data=str(data),split="test",imgsz=cfg["imgsz"],batch=cfg["batch"],device=a.device,
                           workers=0,plots=False,save_json=False,verbose=False,project=str(dest),name="real_test")
    blurred = evaluate_blur(best_model,data,dest,cfg)
    report={"fold":a.fold,"variant":a.variant,"mAP50":float(test.box.map50),"mAP50_95":float(test.box.map),
            "train_seconds":elapsed,"completed_epochs":model.trainer.epoch+1,"peak_vram_bytes":peak_vram,
            "peak_process_rss_bytes":peak_rss,"blur_radius_fraction":.004,"blurred_mAP50":float(blurred.box.map50),
            "blurred_mAP50_95":float(blurred.box.map),"mAP50_95_drop":float(test.box.map-blurred.box.map),
            "batches_per_epoch":len(model.trainer.train_loader),
            "config":cfg,"ultralytics":ultralytics.__version__,
            "initialization":"random","architecture":ARCHITECTURE,
            "architecture_sha256":hashlib.sha256(architecture.encode("utf-8")).hexdigest()}
    (dest/"heldout_metrics.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(dest/"heldout_metrics.json")

if __name__=="__main__":
    import sys
    if "--allow-training" not in sys.argv:
        raise SystemExit("Обучение отключено по умолчанию. Для явного запуска добавьте --allow-training.")
    sys.argv.remove("--allow-training")
    main()
