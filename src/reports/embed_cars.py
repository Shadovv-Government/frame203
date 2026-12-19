import sys as _s, pathlib as _p; _s.path[:0] = [str(_d) for _d in _p.Path(__file__).resolve().parent.parent.iterdir() if _d.is_dir() and not _d.name.startswith('_')]
import random
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from pytorch_fid.inception import InceptionV3

ROOT = Path(__file__).resolve().parents[2]
DS = ROOT / 'work' / 'december' / 'training_from_scratch' / 'yolo_full_fold1_S' / 'images' / 'train'
OUT = ROOT / 'reports' / 'tables' / 'cars_inception_embeddings_fold1.npz'
SEED = 43
dev = torch.device('cuda')
files = sorted(p for p in DS.iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
syn = [str(p) for p in files if p.name.startswith('synthetic_')]
real = [str(p) for p in files if not p.name.startswith('synthetic_')]
random.Random(SEED).shuffle(syn)
syn = sorted(syn[:len(real)])
model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(dev).eval()


def acts(fs):
    out = []
    with torch.no_grad():
        for i in range(0, len(fs), 50):
            b = np.stack([np.asarray(Image.open(p).convert('RGB').resize((299, 299), Image.BILINEAR), dtype=np.float32) / 255.0 for p in fs[i:i + 50]])
            x = torch.from_numpy(b).permute(0, 3, 1, 2).to(dev)
            out.append(model(x)[0].squeeze(3).squeeze(2).cpu().numpy())
    return np.concatenate(out)


R = acts(real)
print('real done', R.shape, flush=True)
S = acts(syn)
print('syn done', S.shape, flush=True)
np.savez_compressed(OUT, real=R, synthetic=S, real_files=np.array([Path(p).name for p in real]), synthetic_files=np.array([Path(p).name for p in syn]))
print('saved', OUT, flush=True)
