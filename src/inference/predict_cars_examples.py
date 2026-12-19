"""Инференс сохранённых весов YOLO на тестовых кадрах Cars. Обучения нет.

Для запуска из work/december/training_from_scratch/runs/<run>/weights/best.pt:
  1. (--verify) повторная оценка на неизменном тесте и сравнение с heldout_metrics.json;
  2. подсчёт попаданий (TP), пропусков (FN) и ложных срабатываний (FP) при conf и IoU;
  3. рисунок с примерами каждого типа и таблица по кадрам.
Результаты пишутся в reports/figures и reports/tables. Это отдельный расчёт и
не заменяет исторические метрики из heldout_metrics.json.
"""
import sys as _s, pathlib as _p; _s.path[:0] = [str(_d) for _d in _p.Path(__file__).resolve().parent.parent.iterdir() if _d.is_dir() and not _d.name.startswith('_')]
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "work" / "december" / "training_from_scratch"
SUFFIX = {"R": "", "R_H": "_H", "R_S": "_S", "R_H_S": "_H_S", "R_S_eq": "_S_eq"}


def dataset_dir(run: str) -> Path:
    fold_part, variant = run.split("_", 1)           # fold1, small_R_H
    mode, tail = variant.split("_", 1)
    return BASE / f"yolo_{mode}_{fold_part}{SUFFIX[tail]}"


def read_gt(label_file: Path, width: int, height: int) -> np.ndarray:
    if not label_file.is_file() or label_file.stat().st_size == 0:
        return np.zeros((0, 4))
    rows = np.loadtxt(label_file, ndmin=2)
    cx, cy, w, h = rows[:, 1] * width, rows[:, 2] * height, rows[:, 3] * width, rows[:, 4] * height
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match(pred: np.ndarray, gt: np.ndarray, thr: float):
    """Жадное сопоставление по убыванию IoU. pred уже отсортирован по уверенности."""
    iou = iou_matrix(pred, gt)
    used_p, used_g, tp = set(), set(), 0
    for flat in np.argsort(-iou, axis=None):
        i, j = divmod(int(flat), max(iou.shape[1], 1))
        if iou.size == 0 or iou[i, j] < thr:
            break
        if i in used_p or j in used_g:
            continue
        used_p.add(i); used_g.add(j); tp += 1
    return tp, len(pred) - tp, len(gt) - tp, used_p, used_g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="fold1_full_R_S")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--device", default="0")
    ap.add_argument("--per-kind", type=int, default=4)
    ap.add_argument("--verify", action="store_true", help="model.val на тесте и сверка с heldout_metrics.json")
    a = ap.parse_args()

    from ultralytics import YOLO
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    weights = BASE / "runs" / a.run / "weights" / "best.pt"
    data = dataset_dir(a.run)
    assert weights.is_file(), f"нет весов {weights}"
    assert (data / "dataset.yaml").is_file(), f"нет набора {data}"
    model = YOLO(str(weights))
    out = {"run": a.run, "weights": weights.relative_to(ROOT).as_posix(), "conf": a.conf, "iou_match": a.iou}

    if a.verify:
        res = model.val(data=str(data / "dataset.yaml"), split="test", imgsz=640, batch=8, device=a.device,
                        workers=0, plots=False, verbose=False, project=str(ROOT / "work" / "reeval"),
                        name=a.run, exist_ok=True)
        hist = json.loads((BASE / "runs" / a.run / "heldout_metrics.json").read_text(encoding="utf-8"))
        out["reeval"] = {"mAP50": float(res.box.map50), "mAP50_95": float(res.box.map),
                         "historical_mAP50": hist["mAP50"], "historical_mAP50_95": hist["mAP50_95"],
                         "abs_diff_mAP50_95": abs(float(res.box.map) - hist["mAP50_95"])}
        print("reeval:", out["reeval"])

    images = sorted((data / "images" / "test").glob("*.jpg"))
    rows = []
    for k in range(0, len(images), 16):
        batch = images[k:k + 16]
        for img, r in zip(batch, model.predict([str(i) for i in batch], conf=a.conf, imgsz=640,
                                                device=a.device, verbose=False)):
            h, w = r.orig_shape
            gt = read_gt(data / "labels" / "test" / f"{img.stem}.txt", w, h)
            order = np.argsort(-r.boxes.conf.cpu().numpy()) if len(r.boxes) else []
            pred = r.boxes.xyxy.cpu().numpy()[order] if len(r.boxes) else np.zeros((0, 4))
            tp, fp, fn, _, _ = match(pred, gt, a.iou)
            rows.append({"image": img.name, "gt": len(gt), "pred": len(pred), "tp": tp, "fp": fp, "fn": fn})
    import csv
    tag = a.run
    (ROOT / "reports" / "tables").mkdir(parents=True, exist_ok=True)
    with (ROOT / "reports" / "tables" / f"cars_predictions_{tag}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    tp, fp, fn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn"))
    out.update({"images": len(rows), "tp": tp, "fp": fp, "fn": fn,
                "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1)})

    good = sorted((r for r in rows if r["fn"] == 0 and r["fp"] == 0 and r["gt"] >= 2), key=lambda r: (-r["gt"], r["image"]))
    miss = sorted((r for r in rows if r["fn"] > 0), key=lambda r: (-r["fn"], r["image"]))
    fals = sorted((r for r in rows if r["fp"] > 0), key=lambda r: (-r["fp"], r["image"]))
    groups = [("Верно найдены все автомобили", good), ("Пропуски (красный пунктир: не найдено)", miss),
              ("Ложные срабатывания (красные рамки без пары)", fals)]
    n = a.per_kind
    fig, axes = plt.subplots(3, n, figsize=(3.6 * n, 10.5), layout="constrained")
    for row, (title, frame) in enumerate(groups):
        for col in range(n):
            ax = axes[row, col]; ax.axis("off")
            if col == 0:
                ax.set_title(title, loc="left", fontsize=10)
            if col >= len(frame):
                continue
            name = frame[col]["image"]
            img = Image.open(data / "images" / "test" / name).convert("RGB")
            w, h = img.size
            ax.imshow(img)
            gt = read_gt(data / "labels" / "test" / f"{Path(name).stem}.txt", w, h)
            r = model.predict(str(data / "images" / "test" / name), conf=a.conf, imgsz=640,
                              device=a.device, verbose=False)[0]
            pred = r.boxes.xyxy.cpu().numpy() if len(r.boxes) else np.zeros((0, 4))
            _, _, _, used_p, used_g = match(pred[np.argsort(-r.boxes.conf.cpu().numpy())] if len(pred) else pred, gt, a.iou)
            for j, b in enumerate(gt):
                ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False,
                                           ec="#1a9850" if j in used_g else "#d73027", lw=2,
                                           ls="-" if j in used_g else "--"))
            srt = pred[np.argsort(-r.boxes.conf.cpu().numpy())] if len(pred) else pred
            for j, b in enumerate(srt):
                if j not in used_p:
                    ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec="#d73027", lw=2))
    fig.suptitle(f"{a.run}: зелёные рамки — разметка найдена, красные — ошибки (conf ≥ {a.conf}, IoU ≥ {a.iou})", fontsize=11)
    (ROOT / "reports" / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "reports" / "figures" / f"cars_prediction_examples_{tag}.png", dpi=110)
    (ROOT / "reports" / "tables" / f"cars_predictions_{tag}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
