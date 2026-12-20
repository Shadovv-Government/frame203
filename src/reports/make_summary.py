"""Сверка и обновление чисел в сводке без замены авторских выводов."""
import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "work/december/training_from_scratch"
OUT = ROOT / "СВОДКА_РЕЗУЛЬТАТОВ.md"
VARIANTS = {
    "Малый исходный набор R": "small_R",
    "R + реальные данные H": "small_R+H",
    "R + синтетика в объёме H": "small_R+S_eq",
    "R + 300 синтетических примеров": "small_R+S",
    "R + H + 300 синтетических примеров": "small_R+H+S",
    "Полный R": "full_R",
    "Полный R + вся принятая синтетика": "full_R+S",
}


def format_score(value):
    return f"{value:.4f}".replace(".", ",")


def tables():
    sms = pd.read_csv(BASE / "sms_experiments.csv")
    if len(sms) != 35:
        raise ValueError("Ожидалось 35 запусков SMS")
    rows = {}
    for name, variant in VARIANTS.items():
        subset = sms[sms.variant == variant]
        if sorted(subset.fold) != list(range(1, 6)):
            raise ValueError(variant)
        scores = []
        cars = variant.replace("+", "_")
        for fold in range(1, 6):
            path = BASE / "runs" / f"fold{fold}_{cars}" / "heldout_metrics.json"
            record = json.loads(path.read_text(encoding="utf-8"))
            if (record["fold"], record["variant"]) != (fold, cars):
                raise ValueError(path)
            scores.append(record["mAP50_95"])
        f1 = format_score(subset.macro_f1.mean())
        ap = format_score(sum(scores) / len(scores))
        rows[name] = f"| {name} | {f1} | {ap} |"

    paired = pd.read_csv(ROOT / "reports/tables/cars_paired_test.csv").set_index("run")
    slices = pd.read_csv(ROOT / "reports/tables/cars_recall_slices.csv")
    tiny = slices[slices.group == "tiny"].set_index("run")
    for run, label in [("fold1_full_R", "Полный R"), ("fold1_full_R_S", "Полный R + S")]:
        values = [int(paired.at[run, k]) for k in ("tp", "fn", "fp")] + [int(tiny.at[run, "tp"])]
        numbers = " | ".join(f"{n:,}".replace(",", " ") for n in values)
        rows[(label, "paired")] = f"| {label} | {numbers} |"
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Обновить числовые строки таблиц")
    args = parser.parse_args()
    rows = tables()
    for path in (OUT, ROOT / "README.md"):
        old = path.read_text(encoding="utf-8")
        lines = old.splitlines()
        expected = set(VARIANTS)
        if path == OUT:
            expected = set(rows)
        seen = set()
        for i, line in enumerate(lines):
            if not line.startswith("| "):
                continue
            fields = line.strip("|").split("|")
            label = fields[0].strip()
            key = (label, "paired") if len(fields) == 5 else label
            if key in expected:
                if key in seen:
                    raise ValueError(f"{path}: повтор варианта {key}")
                lines[i] = rows[key]
                seen.add(key)
        if expected != seen:
            raise ValueError(f"{path}: отсутствуют строки {expected - seen}")
        text = "\n".join(lines) + "\n"
        if text != old:
            if not args.write:
                raise SystemExit(f"{path.name}: значения расходятся с журналами")
            path.write_text(text, encoding="utf-8")
        print(path.name, len(seen), "строк сверено")


if __name__ == "__main__":
    main()
