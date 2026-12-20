"""Перепроверка FID на сохранённых признаках без обучения моделей."""
import random
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
TABLES=ROOT/'reports/tables'


def fid(a,b):
    # След корня произведения ковариаций равен ядерной норме U @ V.T
    # для центрированных матриц, нормированных на sqrt(n-1).
    m,n=a.mean(axis=0,dtype=float),b.mean(axis=0,dtype=float)
    u,v=(a-m)/np.sqrt(len(a)-1),(b-n)/np.sqrt(len(b)-1)
    return ((m-n)**2).sum()+(u**2).sum()+(v**2).sum()-2*np.linalg.svd(u@v.T,compute_uv=False).sum()


def main():
    z=np.load(TABLES/'cars_inception_embeddings_fold1.npz',allow_pickle=False)
    r,s=z['real'],z['synthetic']
    assert r.shape==s.shape==(2755,2048) and np.isfinite(r).all() and np.isfinite(s).all()
    folds=pd.read_csv(ROOT/'work/december/training_from_scratch/cars_folds.csv')
    assert sorted(folds.query("fold==1 and role=='train'").id+'.jpg')==z['real_files'].tolist()
    a=pd.read_csv(ROOT/'work/december/synthetic/cars_fold1/cars_candidates.csv')
    names=sorted(Path(f).name for f in a.query('accepted==1').file)
    sub=names.copy()
    random.Random(43).shuffle(sub)
    assert sorted(sub[:len(r)])==z['synthetic_files'].tolist()
    rng=random.Random(43)
    ix=list(range(len(r)))
    rng.shuffle(ix)
    rng.shuffle(names)
    overlap=len(set(names[:len(r)])&set(z['synthetic_files']))
    h=len(ix)//2
    with threadpool_limits(limits=3):
        data=[['R1 / R2',h,h,fid(r[ix[:h]],r[ix[h:2*h]])],
              ['R / S (NPZ)',len(r),len(s),fid(r,s)]]
    print('Пересечение синтетических ID в выборках FID и проекции',overlap)
    pd.DataFrame(data,columns=['comparison','n_a','n_b','fid']).to_csv(
        TABLES/'cars_feature_check.csv',index=False,float_format='%.6f')


if __name__=='__main__':
    main()
