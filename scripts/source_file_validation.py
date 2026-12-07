"""Evaluate full-file holdout with feature selection restricted to training files."""
from __future__ import annotations

import csv
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'archive-2/archive'
if not DATA.is_dir():
    DATA = ROOT/'archive-2'
OUT = ROOT/'outputs/reports/revision_experiments'
SUMMARY = ROOT/'archive-2/data_summary.csv'
SEED = 42


def choose_files(counts):
    benign = [n for n in counts if '.benign.' in n]
    attack = [n for n in counts if '.benign.' not in n]
    target_b = round(sum(counts[n] for n in benign)*.2)
    target_a = round(sum(counts[n] for n in attack)*.2)
    rng = np.random.default_rng(SEED)
    best = None
    for _ in range(30000):
        b = list(rng.choice(benign, 2, replace=False))
        a = list(rng.choice(attack, 16, replace=False))
        # Represent every device and both attack families in the test set.
        if len({n.split('.')[0] for n in a}) != 9:
            continue
        if not any('.mirai.' in n for n in a) or not any('.gafgyt.' in n for n in a):
            continue
        score = abs(sum(counts[n] for n in b)-target_b)/target_b + abs(sum(counts[n] for n in a)-target_a)/target_a
        if best is None or score < best[0]: best=(score, sorted(b+a))
    if best is None: raise RuntimeError('Could not choose source groups')
    return best[1]


def train_only_ranking(train_files, counts, all_columns):
    rng = np.random.default_rng(SEED)
    samples=[];labels=[]
    start=perf_counter()
    for i, name in enumerate(train_files, 1):
        desired=min(5000, counts[name])
        rate=desired/counts[name]
        taken=0
        for chunk in pd.read_csv(DATA/name, dtype=np.float32, chunksize=100_000):
            if taken >= desired: continue
            mask=rng.random(len(chunk)) < rate
            subset=chunk.loc[mask]
            if len(subset) > desired-taken: subset=subset.iloc[:desired-taken]
            if len(subset):
                samples.append(subset.to_numpy(copy=True));labels.extend([0 if '.benign.' in name else 1]*len(subset))
                taken += len(subset)
        if i%15==0: print(f'Ranking sample: {i}/{len(train_files)} training files',flush=True)
    X=np.concatenate(samples).astype(np.float32, copy=False)
    y=np.asarray(labels,dtype=np.uint8)
    del samples;gc.collect()
    model=RandomForestClassifier(n_estimators=100,random_state=SEED,n_jobs=-1,verbose=1)
    print(f'Fitting source-train ranking on {len(y):,} sampled rows',flush=True)
    fit_start=perf_counter();model.fit(X,y);fit_time=perf_counter()-fit_start
    ranking=sorted(zip(all_columns,model.feature_importances_),key=lambda x:-x[1])
    del X,y,model;gc.collect()
    return ranking, dict(sample_rows=len(labels),sample_benign=labels.count(0),sample_attack=labels.count(1),sample_and_fit_seconds=perf_counter()-start,fit_seconds=fit_time)


def main():
    rows=list(csv.DictReader(SUMMARY.open()))
    counts={r['File Name']:int(r[' Data Count']) for r in rows}
    assert len(counts)==89 and all((DATA/name).is_file() for name in counts)
    all_cols=pd.read_csv(DATA/next(iter(counts)),nrows=0).columns.tolist()
    test_files=set(choose_files(counts));train_files=sorted(set(counts)-test_files)
    ranking,rank_meta=train_only_ranking(train_files,counts,all_cols)
    top20=set(name for name,_ in ranking[:20])
    columns=[name for name in all_cols if name in top20]
    train_n=sum(counts[n] for n in train_files);test_n=sum(counts[n] for n in test_files)
    X_train=np.empty((train_n,20),np.float32);y_train=np.empty(train_n,np.uint8)
    X_test=np.empty((test_n,20),np.float32);y_test=np.empty(test_n,np.uint8)
    train_i=test_i=0
    load_start=perf_counter()
    for i,name in enumerate(sorted(counts,key=lambda s:(int(s.split('.')[0]),s)),1):
        is_test=name in test_files
        X=X_test if is_test else X_train
        y=y_test if is_test else y_train
        cursor=test_i if is_test else train_i
        read=0
        for chunk in pd.read_csv(DATA/name,usecols=columns,dtype=np.float32,chunksize=100_000):
            n=len(chunk)
            X[cursor:cursor+n]=chunk[columns].to_numpy(copy=False)
            y[cursor:cursor+n]=0 if '.benign.' in name else 1
            cursor+=n;read+=n
        if read!=counts[name]:raise ValueError(f'Row mismatch: {name}')
        if is_test:test_i=cursor
        else:train_i=cursor
        if i%15==0 or i==len(counts):print(f'Loaded {i}/89 source files',flush=True)
    assert train_i==train_n and test_i==test_n
    model=RandomForestClassifier(n_estimators=100,random_state=SEED,n_jobs=-1,verbose=1)
    start=perf_counter();model.fit(X_train,y_train);fit=perf_counter()-start
    start=perf_counter();pred=model.predict(X_test);predict=perf_counter()-start
    tn,fp,fn,tp=[int(x) for x in confusion_matrix(y_test,pred,labels=[0,1]).ravel()]
    result=dict(protocol='Whole source CSV files held out; top-20 selected from a random sample of training source files only',seed=SEED,
        train_files=train_files,test_files=sorted(test_files),train_rows=train_n,test_rows=test_n,
        train_benign=int(np.sum(y_train==0)),train_attack=int(np.sum(y_train==1)),
        test_benign=int(np.sum(y_test==0)),test_attack=int(np.sum(y_test==1)),
        ranking_sample=rank_meta,top20_ranked=[dict(rank=i+1,feature=n,importance=float(v)) for i,(n,v) in enumerate(ranking[:20])],
        input_columns=columns,tn=tn,fp=fp,fn=fn,tp=tp,accuracy=(tn+tp)/test_n,
        attack_precision=tp/(tp+fp),attack_recall=tp/(tp+fn),benign_recall=tn/(tn+fp),
        f1=2*tp/(2*tp+fp+fn),loading_seconds=perf_counter()-load_start-fit-predict,
        training_seconds=fit,prediction_seconds=predict)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'source_file_validation.json').write_text(json.dumps(result,indent=2))
    pd.DataFrame([{k:v for k,v in result.items() if not isinstance(v,(dict,list))}]).to_csv(OUT/'source_file_validation.csv',index=False)
    print(f'Source-file test: FP={fp}, FN={fn}, attack recall={result["attack_recall"]:.9f}',flush=True)


if __name__=='__main__':main()
