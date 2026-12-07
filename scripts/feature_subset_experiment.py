"""Recreate the published row-stratified split and compare RF feature counts.

Reads the original source CSVs in the same device/file order used by
export_labeled_devices.py. The ranked features come from the baseline RF trained
on the published training split. Results are saved under outputs/reports.
"""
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
DATA = ROOT / 'archive-2' / 'archive'
if not DATA.is_dir():
    DATA = ROOT / 'archive-2'
OUT = ROOT / 'outputs' / 'reports' / 'revision_experiments'
SUMMARY = ROOT / 'archive-2' / 'data_summary.csv'
IMPORTANCE = ROOT / 'outputs/reports/all_devices_stratified_random_forest_feature_importance.csv'


def main() -> None:
    rows = list(csv.DictReader(SUMMARY.open()))
    sizes = {r['File Name']: int(r[' Data Count']) for r in rows}
    files = [DATA / name for name in sorted(sizes, key=lambda s: (int(s.split('.')[0]), s))]
    assert all(p.is_file() for p in files)
    total = sum(sizes.values())
    benign = sum(n for name, n in sizes.items() if '.benign.' in name)
    attack = total - benign
    first_cols = pd.read_csv(files[0], nrows=0).columns.tolist()
    assert len(first_cols) == 115
    rank = pd.read_csv(IMPORTANCE)['feature'].head(30).tolist()
    cols = [c for c in first_cols if c in set(rank)]
    assert len(cols) == 30
    X = np.empty((total, 30), dtype=np.float32)
    y = np.empty(total, dtype=np.uint8)
    test = np.empty(total, dtype=bool)
    remaining = {0: benign, 1: attack}
    test_remaining = {0: round(benign * .2), 1: round(attack * .2)}
    rng = np.random.default_rng(42)
    cursor = 0
    load_start = perf_counter()
    for i, path in enumerate(files, 1):
        label = 0 if '.benign.' in path.name else 1
        file_rows = 0
        for chunk in pd.read_csv(path, usecols=cols, dtype=np.float32, chunksize=100_000):
            n = len(chunk)
            sl = slice(cursor, cursor + n)
            X[sl] = chunk[cols].to_numpy(copy=False)
            y[sl] = label
            for j in range(n):
                is_test = rng.random() < test_remaining[label] / remaining[label]
                test[cursor + j] = is_test
                test_remaining[label] -= int(is_test)
                remaining[label] -= 1
            cursor += n
            file_rows += n
        if file_rows != sizes[path.name]:
            raise ValueError(f'Row count mismatch for {path.name}: {file_rows}')
        if i % 10 == 0 or i == len(files):
            print(f'Loaded {i}/{len(files)} files, {cursor:,} rows', flush=True)
    assert cursor == total and not any(test_remaining.values())
    assert int(test.sum()) == 1_412_521
    print(f'Loaded in {perf_counter()-load_start:.1f}s; test={int(test.sum()):,}', flush=True)

    results = []
    for k in (5, 10, 15, 20, 30):
        selected = set(rank[:k])
        positions = [j for j, c in enumerate(cols) if c in selected]
        t0 = perf_counter()
        X_train = X[~test][:, positions]
        X_test = X[test][:, positions]
        y_train, y_test = y[~test], y[test]
        prep = perf_counter() - t0
        model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, verbose=1)
        t0 = perf_counter(); model.fit(X_train, y_train); train = perf_counter()-t0
        t0 = perf_counter(); pred = model.predict(X_test); predict = perf_counter()-t0
        tn, fp, fn, tp = [int(x) for x in confusion_matrix(y_test, pred, labels=[0, 1]).ravel()]
        result = dict(features=k, train_rows=len(y_train), test_rows=len(y_test),
                      tn=tn, fp=fp, fn=fn, tp=tp,
                      accuracy=(tn+tp)/len(y_test),
                      attack_precision=tp/(tp+fp) if tp+fp else 0,
                      attack_recall=tp/(tp+fn) if tp+fn else 0,
                      benign_recall=tn/(tn+fp) if tn+fp else 0,
                      f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,
                      preparation_seconds=prep, training_seconds=train,
                      prediction_seconds=predict,
                      input_columns=[cols[j] for j in positions])
        results.append(result)
        print(f'k={k} FP={fp} FN={fn} train={train:.1f}s predict={predict:.2f}s', flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT/'feature_subset_results.json').write_text(json.dumps(results, indent=2))
        del model, X_train, X_test, y_train, y_test, pred
        gc.collect()
    pd.DataFrame([{k:v for k,v in r.items() if k!='input_columns'} for r in results]).to_csv(OUT/'feature_subset_results.csv', index=False)


if __name__ == '__main__':
    main()
