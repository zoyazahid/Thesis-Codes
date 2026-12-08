"""Paired bootstrap on the official test split: is B+ better than R and H, or within noise?

Resamples the 47 test sessions 2000 times (a random seed of H in each resample) and reports the
95% interval of the difference in macro-F1, MAE and AUC. Needs results/ridge_preds.json and the
five prediction files written by train_eval.py (OUT_SUFFIX=_preds).
"""
import glob
import json

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

ridge = json.load(open("results/ridge_preds.json"))["test"]
ridge_by_id = dict(zip(ridge["ids"], ridge["pred_total"]))
seed_files = sorted(glob.glob("results/participant_only_frozen_preds/preds_seed*.json"))
H_runs = [json.load(open(f))["test"] for f in seed_files]

ids = H_runs[0]["ids"]
true = np.array(H_runs[0]["true_total"])
R = np.array([ridge_by_id[i] for i in ids])
H = np.array([run["pred_total"] for run in H_runs])
y = (true >= 10).astype(int)


def scores(pred, idx):
    macro = f1_score(y[idx], (pred[idx] >= 10).astype(int), average="macro")
    mae = np.abs(pred[idx] - true[idx]).mean()
    return np.array([macro, mae, roc_auc_score(y[idx], pred[idx])])


rng = np.random.default_rng(0)
diff = {"B+ - R": [], "B+ - H": []}
for _ in range(2000):
    idx = rng.integers(0, len(y), len(y))
    if y[idx].sum() in (0, len(idx)):      # need both classes for AUC
        continue
    seed = rng.integers(len(H))
    bplus = (R + H[seed]) / 2
    diff["B+ - R"].append(scores(bplus, idx) - scores(R, idx))
    diff["B+ - H"].append(scores(bplus, idx) - scores(H[seed], idx))

for name, values in diff.items():
    values = np.array(values)
    lo, hi = np.percentile(values, [2.5, 97.5], axis=0)
    print(f"{name}: macro-F1 [{lo[0]:+.3f}, {hi[0]:+.3f}]  MAE [{lo[1]:+.2f}, {hi[1]:+.2f}]  AUC [{lo[2]:+.3f}, {hi[2]:+.3f}]")
