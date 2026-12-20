"""Агрегаты для анализа обогащения. Читает готовые выборки и прогнозы."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "work/december/training_from_scratch"
SYNTH = ROOT / "work/december/synthetic"
OUT = ROOT / "reports/tables"


def sms_tables():
    import sys
    sys.path.insert(0, str(ROOT / "src/training"))
    from run_sms_experiments import synthetic_pool, small_synthetic

    original = pd.read_csv(BASE / "sms_original.csv")
    human = pd.read_csv(BASE / "sms_verified_pool.csv")
    folds = pd.read_csv(BASE / "sms_folds.csv")
    path = SYNTH / "sms_full/sms_synthetic.csv"
    profiles, counts = [], []
    for f, split in folds.groupby("fold"):
        train = original[original.id.isin(split.loc[split.role.eq("train"), "id"])]
        ids = set(split.loc[split.small_train.eq(1), "id"])
        syn = synthetic_pool(path, f, pd.concat([original, human]), train)
        assert len(syn) == len(original)
        for tag, data in [("H", human), ("S_eq", small_synthetic(syn, len(human), 42+f, ids)),
                          ("S300", small_synthetic(syn, 300, 42+f, ids)), ("S", syn)]:
            counts.append([f, tag, len(data), data.label.eq("spam").sum(),
                           int(data.method.eq("augmentation").sum()) if tag != "H" else 0])
        if f == 1:
            for tag, data in [("R", original), ("H", human), ("S", syn),
                              ("S_gen", syn[syn.method.eq("generation")])]:
                for label, part in data.groupby("label"):
                    t = part.text
                    profiles.append([tag, label, len(t), t.str.len().median(),
                                     100*t.str.contains(r"\d").mean(),
                                     100*t.str.contains(r"(?i)www\.|https?://").mean()])
    save("sms_profiles", profiles, "source label n median_length digits_pct url_pct")
    save("sms_additions", counts, "fold source n spam augmentation")


def car_tables():
    r = pd.read_csv(BASE / "cars_openimages_boxes.csv")
    h = pd.read_csv(BASE / "cars_verified_boxes.csv")
    s = pd.read_csv(SYNTH / "cars_fold1/cars_candidates.csv", keep_default_na=False)
    assert s.id.is_unique and s.sha256.is_unique
    s["boxes"] = s.boxes_json.map(json.loads)
    assert s.accepted.eq(s.technical_candidate).all()
    assert s.boxes.map(bool).eq(s.accepted.astype(bool)).all()
    scenes = s.groupby("source_group").accepted.agg(["size", "sum"]).reset_index()
    scenes["rate_pct"] = 100 * scenes["sum"] / scenes["size"]
    save("cars_selection", scenes.values, "scene candidates accepted rate_pct")
    accepted = s[s.accepted.eq(1)]
    samples = []
    for f in range(1, 6):
        seq = accepted.sample(frac=1, random_state=52+f).boxes.map(len)
        samples.append([f, len(h), seq.iloc[:44].sum(), seq.iloc[:300].sum()])
    save("cars_additions", samples, "fold H_boxes S_eq_boxes S300_boxes")
    items = []
    for tag, n, boxes in [
        ("R", r.ImageID.nunique(), r[["XMin","YMin","XMax","YMax"]].values),
        ("H", h.image_id.nunique(), h[["x_min","y_min","x_max","y_max"]].values),
        ("S", len(accepted), np.array([b for group in accepted.boxes for b in group]))
    ]:
        x, y, X, Y = boxes.T
        assert ((x>=0)&(y>=0)&(X<=1)&(Y<=1)&(X>x)&(Y>y)).all()
        area = (X-x)*(Y-y)
        center = (abs((x+X)/2-.5)<=.25) & (abs((y+Y)/2-.5)<=.25)
        edge = np.minimum.reduce([x,y,1-X,1-Y]) < .02
        items.append([tag, n, len(boxes), np.median(area)*100,
                      100*(area<.005).mean(), center.mean()*100, edge.mean()*100])
    save("cars_geometry", items, "source frames boxes median_area_pct tiny_pct center_pct edge_pct")
    mixed_frames(r)


def mixed_frames(r):
    path = ROOT / "data/raw/openimages/validation-annotations-bbox.csv"
    if not path.exists():
        path = ROOT / "data/raw/oi/validation-annotations-bbox.csv"
    if not path.exists():
        raise FileNotFoundError("Для анализа исключённых областей нужна таблица Open Images")
    raw = pd.read_csv(path, dtype={"ImageID": str}, low_memory=False)
    groups = set(raw.loc[raw.LabelName.eq("/m/0k4j") & raw.IsGroupOf.eq(1), "ImageID"]) & set(r.ImageID)
    p = pd.read_csv(ROOT / "reports/tables/cars_predictions_fold1_full_R_S.csv")
    p["id"] = p.image.str[:-4]
    split = pd.read_csv(BASE / "cars_folds.csv")
    assert set(p.id) == set(split.query("fold == 1 and role == 'test'").id)
    out = p.groupby(p.id.isin(groups)).agg(frames=("id","size"), fp=("fp","sum"), fn=("fn","sum"))
    out.index.name = "contains_group"
    out["frames_all_folds"] = [r.ImageID.nunique()-len(groups), len(groups)]
    out.to_csv(OUT / "cars_group_frames.csv")


def save(name, rows, columns):
    pd.DataFrame(rows, columns=columns.split()).to_csv(
        OUT / (name+".csv"), index=False, float_format="%.5f")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    sms_tables()
    car_tables()
