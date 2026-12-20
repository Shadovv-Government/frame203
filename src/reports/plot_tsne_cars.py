import sys as _s, pathlib as _p; _s.path[:0] = [str(_d) for _d in _p.Path(__file__).resolve().parent.parent.iterdir() if _d.is_dir() and not _d.name.startswith('_')]
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

ROOT = Path(__file__).resolve().parents[2]
d = np.load(ROOT / 'reports' / 'tables' / 'cars_inception_embeddings_fold1.npz')
R, S = d['real'], d['synthetic']
X = np.vstack([R, S])
y = np.array([0] * len(R) + [1] * len(S))

p = PCA(n_components=2, random_state=43).fit(X)
Zp = p.transform(X)
Z50 = PCA(n_components=50, random_state=43).fit_transform(X)
Zt = TSNE(n_components=2, perplexity=30, init='pca', random_state=43).fit_transform(Z50)

fig, axs = plt.subplots(1, 2, figsize=(13, 5.5))
for ax, Z, t in [(axs[0], Zp, f'PCA (доля дисперсии: {p.explained_variance_ratio_[0]:.2f} + {p.explained_variance_ratio_[1]:.2f})'), (axs[1], Zt, 't-SNE (PCA-50, perplexity=30)')]:
    ax.scatter(*Z[y == 0].T, s=6, alpha=.45, label=f'Реальные (n={len(R)})', color='#0072b2')
    ax.scatter(*Z[y == 1].T, s=6, alpha=.45, label=f'Синтетические (n={len(S)})', color='#d55e00')
    ax.set_title(t); ax.legend(markerscale=3); ax.grid(alpha=.2)
fig.suptitle('Cars, фолд 1: признаки Inception-v3 реальных и синтетических кадров')
fig.tight_layout()
fig.savefig(ROOT / 'reports' / 'figures' / 'cars_real_vs_synthetic_embeddings.png', dpi=160)

from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
model = make_pipeline(PCA(n_components=50, random_state=43), LogisticRegression(max_iter=2000))
acc = cross_val_score(model, X, y, cv=5, scoring='roc_auc')
print('AUC real-vs-synthetic classifier (PCA50, 5-fold):', acc.round(3), acc.mean().round(3))
Cm, Sm = R.mean(0), S.mean(0)
print('centroid dist', float(np.linalg.norm(Cm - Sm)))
