"""Пересечение ложных срабатываний с удалёнными группами Open Images."""
from pathlib import Path
import numpy as np
import pandas as pd
from predict_cars_examples import BASE, ROOT, match


def main():
    source = ROOT / "data/raw/openimages/validation-annotations-bbox.csv"
    if not source.exists():
        source = ROOT / "data/raw/oi/validation-annotations-bbox.csv"
    raw = pd.read_csv(source, dtype={"ImageID": str}, low_memory=False)
    groups = raw.loc[raw.LabelName.eq("/m/0k4j") & raw.IsGroupOf.eq(1)]
    cols = ["XMin","YMin","XMax","YMax"]
    areas = {i:g[cols].values for i,g in groups.groupby("ImageID")}
    gt = pd.read_csv(BASE/"cars_openimages_boxes.csv",dtype={"ImageID":str})
    truth = {i:g[cols].values for i,g in gt.groupby("ImageID")}
    frames = pd.read_csv(BASE/"cars_paired_frames.csv",dtype={"id":str})
    rows = []
    for run, part in frames.groupby("run"):
        preds = pd.read_csv(BASE/(run+"_boxes.csv"),dtype={"id":str})
        preds = preds[preds.confidence>=.25].sort_values("confidence",ascending=False)
        index = {i:g[["xmin","ymin","xmax","ymax"]].values for i,g in preds.groupby("id")}
        mixed = part[part.id.isin(areas)]
        hits = 0
        for row in mixed.itertuples():
            pred = index.get(row.id,np.empty((0,4)))
            _,fp,_,used,_ = match(pred,truth[row.id],.50)
            assert fp == row.fp
            for j,(x,y,X,Y) in enumerate(pred):
                if j in used:
                    continue
                left,top,right,bottom = areas[row.id].T
                intersection = np.maximum(0,np.minimum(X,right)-np.maximum(x,left))*np.maximum(
                    0,np.minimum(Y,bottom)-np.maximum(y,top))
                hits += int(np.any(intersection >= .5*(X-x)*(Y-y)))
        rows.append([run,len(mixed),part.fp.sum(),mixed.fp.sum(),hits])
    out = pd.DataFrame(rows,columns=["run","mixed_frames","all_fp","mixed_fp","fp_half_inside_group"])
    print(out.to_string(index=False))
    out.to_csv(ROOT/"reports/tables/cars_fp_groups.csv",index=False)


if __name__=="__main__":
    main()
