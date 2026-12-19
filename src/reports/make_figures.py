import sys as _s, pathlib as _p; _s.path[:0] = [str(_d) for _d in _p.Path(__file__).resolve().parent.parent.iterdir() if _d.is_dir() and not _d.name.startswith('_')]
import json, math, csv
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'work' / 'december' / 'training_from_scratch'
RUNS = BASE / 'runs'
OUT = ROOT / 'reports' / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}
CV = ['small_R', 'small_R_H', 'small_R_S_eq', 'small_R_S', 'small_R_H_S', 'full_R', 'full_R_S']
SV = ['small_R', 'small_R+H', 'small_R+S_eq', 'small_R+S', 'small_R+H+S', 'full_R', 'full_R+S']
COL = {v: c for v, c in zip(CV, ['#999999', '#e69f00', '#56b4e9', '#009e73', '#0072b2', '#555555', '#d55e00'])}


def ci(v):
    v = np.asarray(v, float)
    n = len(v)
    h = T975[n - 1] * v.std(ddof=1) / math.sqrt(n)
    return v.mean(), h


def bars(ax, names, data, ylabel, title, fmt, cols=None):
    for i, n in enumerate(names):
        m, h = ci(data[n])
        ax.bar(i, m, yerr=h, capsize=4, color=(cols or {}).get(n, '#4c78a8'), alpha=.85)
        ax.scatter([i] * len(data[n]), data[n], color='k', s=14, zorder=3)
        ax.text(i, m + h + 0.005 * (ax.get_ylim()[1] or 1), fmt % m, ha='center', va='bottom', fontsize=8)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha='right')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis='y', alpha=.3)


cars = {v: {} for v in CV}
curves = {v: [] for v in CV}
for v in CV:
    for k in range(1, 6):
        d = RUNS / f'fold{k}_{v}'
        if (d / 'heldout_metrics.json').exists():
            cars[v][k] = json.loads((d / 'heldout_metrics.json').read_text(encoding='utf-8'))
        if (d / 'results.csv').exists():
            df = pd.read_csv(d / 'results.csv')
            df.columns = [c.strip() for c in df.columns]
            curves[v].append(df)

fig, ax = plt.subplots(figsize=(9, 5))
bars(ax, CV, {v: [cars[v][k]['mAP50'] for k in sorted(cars[v])] for v in CV}, 'mAP50 (test)', 'Cars: mAP50 по вариантам (точки — фолды, усы — 95% ДИ)', '%.3f', COL)
ax.set_ylim(0, 0.85)
fig.tight_layout(); fig.savefig(OUT / 'cars_map50_bars.png', dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 5))
bars(ax, CV, {v: [cars[v][k]['mAP50_95'] for k in sorted(cars[v])] for v in CV}, 'mAP50–95 (test)', 'Cars: mAP50–95 по вариантам', '%.3f', COL)
ax.set_ylim(0, 0.65)
fig.tight_layout(); fig.savefig(OUT / 'cars_map5095_bars.png', dpi=160); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(13, 5))
for ax, grp, t in [(axs[0], ['small_R', 'small_R_H', 'small_R_S_eq', 'small_R_S', 'small_R_H_S'], 'Малый режим'), (axs[1], ['full_R', 'full_R_S'], 'Полный режим')]:
    for v in grp:
        L = max(len(d) for d in curves[v])
        M = np.full((len(curves[v]), L), np.nan)
        for i, d in enumerate(curves[v]):
            M[i, :len(d)] = d['metrics/mAP50(B)'].values
        mean = np.nanmean(M, 0)
        sd = np.nanstd(M, 0)
        x = np.arange(1, L + 1)
        ax.plot(x, mean, label=v, color=COL[v])
        ax.fill_between(x, mean - sd, mean + sd, color=COL[v], alpha=.15)
    ax.set_title(f'{t}: mAP50 на val по эпохам (среднее ± std)')
    ax.set_xlabel('Эпоха'); ax.set_ylabel('mAP50'); ax.grid(alpha=.3); ax.legend()
fig.tight_layout(); fig.savefig(OUT / 'cars_learning_curves.png', dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 5))
w = .38
x = np.arange(len(CV))
c = [np.mean([cars[v][k]['mAP50'] for k in cars[v]]) for v in CV]
b = [np.mean([cars[v][k]['blurred_mAP50'] for k in cars[v]]) for v in CV]
ax.bar(x - w / 2, c, w, label='чистые кадры', color='#4c78a8')
ax.bar(x + w / 2, b, w, label='размытие', color='#f58518')
ax.set_xticks(x); ax.set_xticklabels(CV, rotation=30, ha='right')
ax.set_ylabel('mAP50 (среднее по фолдам)'); ax.set_title('Cars: устойчивость к размытию'); ax.legend(); ax.grid(axis='y', alpha=.3)
fig.tight_layout(); fig.savefig(OUT / 'cars_blur_robustness.png', dpi=160); plt.close(fig)

sms = {v: {} for v in SV}
with open(BASE / 'sms_experiments.csv', encoding='utf-8') as fh:
    for r in csv.DictReader(fh):
        if r['variant'] in sms:
            sms[r['variant']][int(r['fold'])] = float(r['macro_f1'])
fig, ax = plt.subplots(figsize=(9, 5))
bars(ax, SV, {v: [sms[v][k] for k in sorted(sms[v])] for v in SV}, 'macro-F1', 'SMS: macro-F1 по вариантам (точки — фолды, усы — 95% ДИ)', '%.4f')
ax.set_ylim(0.92, 0.99)
fig.tight_layout(); fig.savefig(OUT / 'sms_macro_f1_bars.png', dpi=160); plt.close(fig)
print(sorted(p.name for p in OUT.glob('*.png')))
