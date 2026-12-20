"""Сопоставление геометрии, отбора и полноты Cars. Веса не требуются."""
from pathlib import Path
import argparse
import io
import hashlib
import json
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
TAB = ROOT / "reports/tables"
FIG = ROOT / "reports/figures"


def examples(archive):
    manifest = pd.read_csv(ROOT / "work/december/synthetic/cars_fold1/cars_candidates.csv").set_index("attempt")
    examples = [(4532, "Вид сверху · отказ"), (372, "Вид сверху · принят"), (3607, "Улица · принят")]
    fig, axes = plt.subplots(1,3,figsize=(12,4.6),layout="constrained")
    with zipfile.ZipFile(archive) as z:
        prefix = "" if manifest.iloc[0].file in z.namelist() else "work/december/synthetic/cars_fold1/"
        for ax, (attempt, name) in zip(axes, examples):
            row = manifest.loc[attempt]
            buf = z.read(prefix + row.file)
            assert hashlib.sha256(buf).hexdigest()==row.sha256
            img = Image.open(io.BytesIO(buf))
            ax.imshow(img, extent=(0,1,1,0))
            boxes=json.loads(row.boxes_json)
            for x,y,X,Y in boxes:
                ax.add_patch(plt.Rectangle((x,y), X-x,Y-y,fill=False,edgecolor="#00ffcb",lw=1.6))
            ax.set_title(name)
            ax.set_xlabel(f"№ {attempt:05d}  ·  рамок {len(boxes)}")
            ax.set(xticks=[],yticks=[])
    fig.savefig(FIG / "cars_selection_examples.png", dpi=155)
    plt.close(fig)


def bars(values, labels, names, name):
    fig,ax=plt.subplots(figsize=(10.5,3.8),layout="constrained")
    w=.75/len(names)
    for j,(row,label,color) in enumerate(zip(values, names,["#215375","#b35422","#127567"])):
        x=np.arange(len(labels))+(j-(len(names)-1)/2)*w
        bars=ax.bar(x,row,width=w*.92,label=label,color=color)
        ax.bar_label(bars,fmt="%.1f",padding=3,fontsize=9)
    ax.set_xticks(np.arange(len(labels)),labels)
    ax.set_ylabel("Доля, %" if "geometry" in name else "Полнота, %")
    ax.set_ylim(0,np.max(values)*1.18)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=3,frameon=False)
    ax.spines[["top","right"]].set_visible(False)
    fig.savefig(FIG / (name+".png"),dpi=155)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path)
    args=parser.parse_args()
    g=pd.read_csv(TAB/"cars_geometry.csv").set_index("source")
    bars(g.loc[["R","H","S"],["tiny_pct","center_pct","edge_pct"]].values,
         ["Мельче 0,5% кадра","Центральная область","У края кадра"],
         ["Исходные R","Дополнение H","Синтетика S"],"cars_geometry_comparison")
    sl=pd.read_csv(TAB/"cars_recall_slices.csv").pivot(index="run",columns="group",values="recall")
    bars(100*sl.loc[["fold1_full_R","fold1_full_R_S"],["tiny","larger","one","many"]].values,
         ["Площадь < 0,5%","Площадь ≥ 0,5%","Одна машина","Несколько машин"],
         ["Полный R","Полный R + S"],"cars_paired_recall")
    if args.archive:
        examples(args.archive)
