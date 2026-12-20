"""Сверка JPEG с манифестом. Проверяет целостность, без оценки качества меток."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import zipfile

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
BASE = Path("work/december/synthetic/cars_fold1")


def verify(archive):
    with (ROOT / BASE / 'cars_candidates.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    expected = {r["file"] for r in rows}
    if len(expected) != 4658 or len(expected) != len(rows):
        raise ValueError("Нарушена полнота или уникальность имён в манифесте")
    counts = Counter()
    seen = set()
    with zipfile.ZipFile(archive) as z:
        prefix = "" if rows[0]["file"] in z.namelist() else BASE.as_posix() + "/"
        actual = [name[len(prefix):] for name in z.namelist()
                  if name.startswith(prefix + "images/") and not name.endswith("/")]
        if len(actual) != len(rows) or set(actual) != expected:
            raise ValueError("Состав архива отличается от манифеста")
        for r in rows:
            data = z.read(prefix + r["file"])
            digest = sha256(data).hexdigest()
            if digest != r["sha256"] or digest in seen:
                raise ValueError(f"{r['id']}: неверный SHA-256 или повтор файла")
            seen.add(digest)
            with Image.open(io.BytesIO(data)) as img:
                if img.format != "JPEG" or img.size != (512, 512):
                    raise ValueError(f"{r['id']}: неверный формат или размер")
                img.load()
            boxes = json.loads(r['boxes_json'])
            if r["accepted"] not in {"0", "1"}:
                raise ValueError(f"{r['id']}: неверный флаг отбора")
            counts["decoded"] += 1
            if r["accepted"] == "1":
                counts["accepted"] += 1
                counts["accepted_boxes"] += len(boxes)
    counts["unique_sha256"] = len(seen)
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    result = verify(parser.parse_args().archive)
    out = ROOT / "reports/tables/cars_archive_check.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=result, lineterminator="\n")
        writer.writeheader()
        writer.writerow(result)
    print(result)
