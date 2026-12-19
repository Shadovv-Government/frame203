"""Run both SMS experiments on saved folds and a validated synthetic input."""
import sys as _s, pathlib as _p; _s.path[:0] = [str(_d) for _d in _p.Path(__file__).resolve().parent.parent.iterdir() if _d.is_dir() and not _d.name.startswith('_')]
import argparse
import random
import re
from pathlib import Path
import time
import warnings
from threading import Event, Thread

import psutil
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, f1_score, log_loss, recall_score
from sklearn.pipeline import make_pipeline
from prepare_training import ROOT, SEED, template

def synthetic_pool(path, fold, raw, original_train):
    d=pd.read_csv(path, dtype={"id":str,"parent_id":str},keep_default_na=False)
    needed={"id","text","label","fold","method","source_group","parent_id","accepted"}
    if not needed <= set(d):
        raise ValueError(f"В синтетике нет колонок {sorted(needed-set(d))}")
    d=d[(d.fold.eq(fold)) & d.accepted.eq(1)].copy()
    if d.empty: raise ValueError(f"Фолд {fold}: нет принятой синтетики")
    if not d.label.isin(["ham","spam"]).all() or d.id.duplicated().any() or d.text.str.strip().eq("").any():
        raise ValueError("Пустые записи, повторные ID или неверные классы")
    aug = d.loc[d.method.eq("augmentation")]
    if aug.parent_id.eq("").any() or d.loc[d.method.eq("generation"),"parent_id"].ne("").any():
        raise ValueError("ID исходника обязателен только для аугментаций")
    if set(aug.parent_id)-set(original_train.id):
        raise ValueError("Аугментация ссылается на исходник вне train")
    parent = original_train.set_index("id")
    if not (aug.label.eq(aug.parent_id.map(parent.label)).all() and
            aug.source_group.eq(aug.parent_id.map(parent.group)).all()):
        raise ValueError("Класс или группа аугментации не совпадает с исходником")
    if d.source_group.str.strip().eq("").any() or not d.method.isin(["generation","augmentation"]).all():
        raise ValueError("Не указана группа происхождения или метод")
    d["norm"]=d.text.map(template)
    known=set(raw.text.map(template))
    if d.norm.duplicated().any() or set(d.norm)&known or d.norm.eq("").any():
        raise ValueError(f"Фолд {fold}: дубли шаблонов синтетики или пересечение с реальными SMS")
    if d.method.eq("augmentation").mean()>.25:
        raise ValueError(f"Фолд {fold}: доля аугментаций превышает 25%")
    return d

def small_synthetic(d, n, seed, available_parents):
    d=d[d.parent_id.eq("") | d.parent_id.isin(available_parents)].copy()
    # Фиксируем объём и ограничение доли аугментаций в малой партии.
    a=d[d.method.eq("augmentation")].sample(frac=1,random_state=seed)
    g=d[d.method.eq("generation")].sample(frac=1,random_state=seed+1)
    n_aug=min(len(a),n//4,max(0,round(n*len(a)/max(1,len(a)+len(g)))))
    n_aug=max(n_aug,n-len(g))
    if n_aug>min(n//4,len(a)): raise ValueError(f"Не хватает синтетики для малого контроля из {n} записей")
    chosen=pd.concat([g.iloc[:n-n_aug],a.iloc[:n_aug]],ignore_index=True)
    if n>=2 and chosen.label.nunique()!=2:
        raise ValueError("В малой синтетической партии не представлены оба класса; проверьте баланс")
    return chosen

def perturb(text, rng):
    """Simulate a single adjacent-character typo in a subset of words."""
    def typo(match):
        word = match.group()
        if rng.random() >= .15:
            return word
        i = rng.randrange(1, len(word)-2)
        return word[:i]+word[i+1]+word[i]+word[i+2:]
    return re.sub(r"[A-Za-z]{5,}", typo, text)


def fit_with_memory(model, text, label):
    """Measure sampled resident memory while fitting one pipeline."""
    process = psutil.Process()
    initial_rss = process.memory_info().rss
    peak_rss = initial_rss
    finished = Event()

    def sample():
        nonlocal peak_rss
        while not finished.wait(.005):
            peak_rss = max(peak_rss, process.memory_info().rss)

    monitor = Thread(target=sample, daemon=True)
    monitor.start()
    start = time.perf_counter()
    try:
        model.fit(text, label)
    finally:
        elapsed = time.perf_counter()-start
        finished.set()
        monitor.join()
        peak_rss = max(peak_rss, process.memory_info().rss)
    return elapsed, initial_rss, peak_rss


def convergence_curve(model, train, validation, fold, variant):
    """Recreate L-BFGS fits under increasing iteration limits."""
    vectorizer = model.named_steps["tfidfvectorizer"]
    x_train = vectorizer.transform(train.text)
    x_val = vectorizer.transform(validation.text)
    params = model.named_steps["logisticregression"].get_params()
    rows = []
    for limit in (1, 2, 4, 8, 16, 32, 64, 128):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            fit = LogisticRegression(**(params | {"max_iter": limit})).fit(x_train, train.label)
        tp = fit.predict_proba(x_train)
        vp = fit.predict_proba(x_val)
        rows.append(dict(fold=fold,variant=variant,max_iter=limit,iterations=int(fit.n_iter_[0]),
                         train_log_loss=log_loss(train.label,tp,labels=fit.classes_),
                         validation_log_loss=log_loss(validation.label,vp,labels=fit.classes_),
                         train_accuracy=accuracy_score(train.label,fit.classes_[tp.argmax(axis=1)]),
                         validation_accuracy=accuracy_score(validation.label,fit.classes_[vp.argmax(axis=1)])))
        if fit.n_iter_[0] < limit:
            break
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared",type=Path,default=ROOT/"work/december/training")
    p.add_argument("--synthetic",type=Path,required=True)
    p.add_argument("--small-synthetic",type=int,default=0,help="0 означает объём ручной партии")
    p.add_argument("--expected-full-synthetic",type=int,help="Проверить точный объём S в каждом фолде")
    p.add_argument("--out",type=Path,help="Каталог результатов, по умолчанию --prepared")
    p.add_argument("--diagnostics",action="store_true",help="Сохранить прогнозы для интервалов и кривые сходимости")
    a=p.parse_args()
    base=a.prepared
    src=pd.read_csv(base/"sms_original.csv",dtype={"id":str})
    folds=pd.read_csv(base/"sms_folds.csv",dtype={"id":str})
    gold=pd.read_csv(base/"sms_verified_pool.csv")
    raw=pd.concat([src,gold],ignore_index=True)
    records=[]
    predictions=[]
    convergence=[]
    output=a.out or base
    output.mkdir(parents=True,exist_ok=True)
    for f, fold in folds.groupby("fold"):
        full=src.merge(fold.loc[fold.role.eq("train"),["id","small_train"]],on="id",validate="one_to_one")
        small=full[full.small_train.eq(1)].copy()
        test=src.merge(fold.loc[fold.role.eq("test"),["id"]],on="id",validate="one_to_one")
        validation=src.merge(fold.loc[fold.role.eq("validation"),["id"]],on="id",validate="one_to_one")
        random_gen = random.Random(SEED+f)
        noisy_test = [perturb(text, random_gen) for text in test.text]
        syn=synthetic_pool(a.synthetic,f,raw,full)
        if a.expected_full_synthetic is not None and len(syn)!=a.expected_full_synthetic:
            p.error(f"Фолд {f}: ожидалось {a.expected_full_synthetic} синтетических SMS, получено {len(syn)}")
        eq=small_synthetic(syn,len(gold),SEED+f,set(small.id))
        smaller=eq if not a.small_synthetic or a.small_synthetic==len(gold) else small_synthetic(
            syn,a.small_synthetic,SEED+f,set(small.id))
        specs=[("small_R",small,[]),("small_R+H",small,[gold]),("small_R+S",small,[smaller]),
               ("small_R+H+S",small,[gold,smaller]),("small_R+S_eq",small,[eq]),
               ("full_R",full,[]),("full_R+S",full,[syn])]
        for name, origin, extras in specs:
            train=pd.concat([origin,*extras],ignore_index=True)
            model=make_pipeline(TfidfVectorizer(analyzer="char",ngram_range=(3,5),min_df=2,sublinear_tf=True),
                                LogisticRegression(max_iter=1000,class_weight="balanced",random_state=SEED))
            elapsed, initial_rss, peak_rss = fit_with_memory(model, train.text, train.label)
            preds=model.predict(test.text)
            noisy_preds=model.predict(noisy_test)
            clean=f1_score(test.label,preds,average="macro")
            noisy=f1_score(test.label,noisy_preds,average="macro")
            if a.diagnostics:
                predictions.append(test[["id","group","label"]].assign(
                    fold=f,variant=name,predicted=preds,predicted_with_typos=noisy_preds))
                convergence.extend(convergence_curve(model,train,validation,f,name))
            records.append(dict(fold=f,variant=name,train=len(train),test=len(test),train_seconds=elapsed,
                                validation_macro_f1=f1_score(validation.label,model.predict(validation.text),average="macro"),
                                macro_f1=clean,noisy_macro_f1=noisy,macro_f1_drop=clean-noisy,
                                spam_recall=recall_score(test.label,preds,pos_label="spam"),
                                initial_rss_mib=initial_rss/2**20,peak_rss_mib=peak_rss/2**20,
                                iterations=int(model.named_steps["logisticregression"].n_iter_[0]),
                                seed=SEED,initialization="fit_from_scratch"))
        print(f"SMS: фолд {f} завершён",flush=True)
    report=pd.DataFrame(records)
    report.to_csv(output/"sms_experiments.csv",index=False)
    if a.diagnostics:
        pd.concat(predictions,ignore_index=True).to_csv(output/"sms_oof_predictions.csv",index=False)
        pd.DataFrame(convergence).to_csv(output/"sms_convergence.csv",index=False)
    summary=report.groupby("variant")[["macro_f1","noisy_macro_f1","macro_f1_drop","spam_recall","train_seconds"]].agg(["mean","std"])
    summary.to_csv(output/"sms_experiments_summary.csv")
    print(summary["macro_f1"])

if __name__=="__main__":
    import sys
    if "--allow-training" not in sys.argv:
        raise SystemExit("Обучение отключено по умолчанию. Для явного запуска добавьте --allow-training.")
    sys.argv.remove("--allow-training")
    main()
