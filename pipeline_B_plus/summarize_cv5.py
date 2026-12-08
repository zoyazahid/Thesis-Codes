"""Summarise the participant-level 5-fold check written by cv5_bplus.py (results/cv5/fold*.json).

Prints mean ± SD over folds for R, H and B+, and writes only the aggregate numbers to
results/cv5_summary.json (the per-fold files hold session ids and labels and stay private).
"""
import glob
import json

import numpy as np

folds = [json.load(open(f)) for f in sorted(glob.glob("results/cv5/fold*.json"))]
assert len(folds) == 5, f"only {len(folds)} folds finished"

summary = {}
for model in ["R", "H", "B+"]:
    summary[model] = {}
    for metric in ["f1", "macro_f1", "accuracy", "auc", "mae"]:
        values = [f[model][metric] for f in folds]
        summary[model][metric] = [round(float(np.mean(values)), 3), round(float(np.std(values)), 3)]
    print(model.ljust(3), "  ".join(f"{m} {a:.3f}±{s:.3f}" for m, (a, s) in summary[model].items()))

summary["folds_where_bplus_has_best_macro_f1"] = sum(
    f["B+"]["macro_f1"] >= max(f["R"]["macro_f1"], f["H"]["macro_f1"]) for f in folds)
summary["per_fold_macro_f1"] = {m: [round(f[m]["macro_f1"], 3) for f in folds] for m in ["R", "H", "B+"]}
json.dump(summary, open("results/cv5_summary.json", "w"), indent=1)
