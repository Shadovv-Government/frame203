"""Реестр экспериментов и артефактов по уже выполненным запускам.

Скрипт ничего не обучает. Он читает первичные файлы (heldout_metrics.json, args.yaml,
manifest_summary.json, sms_experiments.csv), считает SHA-256 весов YOLO, копирует
их в резервную папку рядом с проектом (если указан --backup) и пишет:
  docs/experiment_registry.csv   одна строка = один запуск (Cars и SMS)
  docs/artifacts_sha256.csv      контрольные суммы всех найденных весов
"""
import sys as _s, pathlib as _p; _s.path[:0] = [str(_d) for _d in _p.Path(__file__).resolve().parent.parent.iterdir() if _d.is_dir() and not _d.name.startswith('_')]
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "work" / "december" / "training_from_scratch"
RUNS = BASE / "runs"
SUFFIX = {"R": "", "R_H": "_H", "R_S": "_S", "R_H_S": "_H_S", "R_S_eq": "_S_eq"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def cars_rows(backup: Path | None):
    rows, sums = [], []
    for folder in sorted(RUNS.glob("fold*_*")):
        metrics_file = folder / "heldout_metrics.json"
        if not metrics_file.is_file() or "smoke" in folder.name:
            continue
        m = json.loads(metrics_file.read_text(encoding="utf-8"))
        mode, tail = m["variant"].split("_", 1)
        manifest = BASE / f"yolo_{mode}_fold{m['fold']}{SUFFIX[tail]}" / "manifest_summary.json"
        s = json.loads(manifest.read_text(encoding="utf-8"))
        weights = {}
        for name in ("best", "last"):
            w = folder / "weights" / f"{name}.pt"
            if w.is_file():
                digest = sha256(w)
                weights[name] = (rel(w), digest)
                dest = ""
                if backup is not None:
                    target = backup / "yolo_runs" / folder.name / f"{name}.pt"
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.exists():
                        shutil.copy2(w, target)
                    assert sha256(target) == digest, f"copy mismatch {target}"
                    dest = str(target)
                sums.append({"run": folder.name, "file": f"{name}.pt", "path": rel(w),
                             "bytes": w.stat().st_size, "sha256": digest, "backup": dest})
        c = m["config"]
        rows.append({
            "task": "cars", "run_id": folder.name, "variant": m["variant"], "fold": m["fold"],
            "seed": c["seed"], "n_original_train": s["original"]["train"],
            "n_human_added": s["enrichment"]["human_train"],
            "n_synthetic_added": s["enrichment"]["synthetic_train"],
            "n_train_total": s["materialized"]["train"], "n_test": s["materialized"]["test"],
            "model": m["architecture"], "initialization": m["initialization"],
            "pretrained": c["pretrained"], "epochs_config": c["epochs"],
            "epochs_done": m["completed_epochs"], "imgsz": c["imgsz"], "batch": c["batch"],
            "optimizer": c["optimizer"], "software": f"ultralytics {m['ultralytics']}",
            "metric_main_name": "mAP50-95", "metric_main": round(m["mAP50_95"], 6),
            "metric_second_name": "mAP50", "metric_second": round(m["mAP50"], 6),
            "metric_perturbed": round(m["blurred_mAP50_95"], 6),
            "train_seconds": round(m["train_seconds"], 1),
            "peak_mem_gib": round(m["peak_vram_bytes"] / 2**30, 3),
            "metrics_file": rel(metrics_file), "args_file": rel(folder / "args.yaml"),
            "log_file": rel(folder / "results.csv"),
            "best_pt": weights.get("best", ("", ""))[0], "best_sha256": weights.get("best", ("", ""))[1],
            "last_pt": weights.get("last", ("", ""))[0],
        })
    return rows, sums


def sms_rows():
    import pandas as pd
    df = pd.read_csv(BASE / "sms_experiments.csv")
    rows = []
    for r in df.itertuples():
        rows.append({
            "task": "sms", "run_id": f"fold{r.fold}_{r.variant}", "variant": r.variant,
            "fold": r.fold, "seed": r.seed, "n_train_total": r.train, "n_test": r.test,
            "model": "TfidfVectorizer(char 3-5) + LogisticRegression(max_iter=1000, balanced)",
            "initialization": r.initialization, "pretrained": False,
            "metric_main_name": "macro-F1", "metric_main": round(r.macro_f1, 6),
            "metric_second_name": "spam recall", "metric_second": round(r.spam_recall, 6),
            "metric_perturbed": round(r.noisy_macro_f1, 6),
            "train_seconds": round(r.train_seconds, 3), "peak_mem_gib": round(r.peak_rss_mib / 1024, 4),
            "metrics_file": rel(BASE / "sms_experiments.csv"),
            "log_file": rel(BASE / "sms_convergence.csv"),
            "best_pt": "", "best_sha256": "", "last_pt": "",
        })
    return rows


def write_csv(path: Path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backup", type=Path, help="папка для копии весов (вне репозитория)")
    a = ap.parse_args()
    cars, sums = cars_rows(a.backup)
    sms = sms_rows()
    extra = ROOT / "work" / "december" / "weights" / "yolo26n.pt"
    if extra.is_file():
        sums.append({"run": "prelabel_detector", "file": "yolo26n.pt", "path": rel(extra),
                     "bytes": extra.stat().st_size, "sha256": sha256(extra), "backup": ""})
    write_csv(ROOT / "docs" / "experiment_registry.csv", cars + sms)
    write_csv(ROOT / "docs" / "artifacts_sha256.csv", sums)
    print("cars runs:", len(cars), "sms runs:", len(sms), "weights hashed:", len(sums))
