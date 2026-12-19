import sys as _s, pathlib as _p; _s.path[:0] = [str(_d) for _d in _p.Path(__file__).resolve().parent.parent.iterdir() if _d.is_dir() and not _d.name.startswith('_')]
import csv, random, sys, time
from pathlib import Path
import numpy as np
import torch
from pytorch_fid.inception import InceptionV3
from pytorch_fid.fid_score import get_activations, calculate_frechet_distance

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'work' / 'december' / 'training_from_scratch'
DS = BASE / 'yolo_full_fold1_S' / 'images' / 'train'
OUT = ROOT / 'reports' / 'tables'
OUT.mkdir(parents=True, exist_ok=True)
SEED = 43
dev = torch.device('cuda')

files = sorted(p for p in DS.iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
syn = [str(p) for p in files if p.name.startswith('synthetic_')]
real = [str(p) for p in files if not p.name.startswith('synthetic_')]
print('real', len(real), 'syn', len(syn), flush=True)

model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(dev).eval()


def acts(fs):
    t = time.time()
    from PIL import Image
    out = []
    with torch.no_grad():
        for i in range(0, len(fs), 50):
            b = np.stack([np.asarray(Image.open(p).convert('RGB').resize((299, 299), Image.BILINEAR), dtype=np.float32) / 255.0 for p in fs[i:i + 50]])
            x = torch.from_numpy(b).permute(0, 3, 1, 2).to(dev)
            out.append(model(x)[0].squeeze(3).squeeze(2).cpu().numpy())
    a = np.concatenate(out)
    print(f'  {len(fs)} images, {time.time()-t:.0f}s', flush=True)
    return a


def fid(a, b):
    return float(calculate_frechet_distance(a.mean(0), np.cov(a, rowvar=False), b.mean(0), np.cov(b, rowvar=False)))


Ar = acts(real)
As = acts(syn)
rng = random.Random(SEED)
idx = list(range(len(real)))
rng.shuffle(idx)
h = len(idx) // 2
A1, A2 = Ar[idx[:h]], Ar[idx[h:2 * h]]
sidx = list(range(len(syn)))
rng.shuffle(sidx)
As_h = As[sidx[:h]]
As_n = As[sidx[:len(real)]]

rows = [
    ('real_half1_vs_real_half2 (control)', h, h, fid(A1, A2)),
    ('real_half1_vs_synthetic_subsample', h, h, fid(A1, As_h)),
    ('real_half2_vs_synthetic_subsample', h, h, fid(A2, As_h)),
    ('real_all_vs_synthetic_subsample', len(real), len(real), fid(Ar, As_n)),
    ('real_all_vs_synthetic_all', len(real), len(syn), fid(Ar, As)),
]
with open(OUT / 'cars_fid.csv', 'w', newline='', encoding='utf-8') as fh:
    w = csv.writer(fh)
    w.writerow(['comparison', 'n_a', 'n_b', 'fid', 'seed', 'inception_dims'])
    for r in rows:
        w.writerow([*r, SEED, 2048])
        print(r, flush=True)
