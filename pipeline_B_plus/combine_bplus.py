"""Pipeline B+ = mean of Pipeline B Ridge (R) and the base-paper hierarchical model (H); depressed if estimate >= 10.
Implements PREREGISTRATION.md exactly (no tuned parameters). Reports development first, then test (per seed + mean/SD)."""
import json, glob, math, numpy as np
from sklearn.metrics import f1_score, roc_auc_score, mean_absolute_error, mean_squared_error

R = json.load(open("results/ridge_preds.json"))
seeds = sorted(glob.glob("results/participant_only_frozen_preds/preds_seed*.json"))
assert len(seeds) == 5, f"{len(seeds)} seeds finished"

def m(pred, true):
    pred, true = np.asarray(pred), np.asarray(true); yb, pb = (true >= 10).astype(int), (pred >= 10).astype(int)
    return {"f1_depressed": f1_score(yb, pb, zero_division=0), "macro_f1": f1_score(yb, pb, average="macro"),
            "accuracy": (yb == pb).mean(), "auc": roc_auc_score(yb, pred), "mae": mean_absolute_error(true, pred),
            "rmse": math.sqrt(mean_squared_error(true, pred)), "recall": (pb[yb == 1] == 1).mean(),
            "precision": (yb[pb == 1] == 1).mean() if pb.sum() else 0.0}

out = {}
for split in ["dev", "test"]:
    r = dict(zip(R[split]["ids"], R[split]["pred_total"])); rows = {"R (Pipeline B Ridge)": [], "H (base paper)": [], "B+ = (R+H)/2": []}
    for f in seeds:
        h = json.load(open(f))[split]
        ids, ht, tt = h["ids"], np.array(h["pred_total"]), np.array(h["true_total"])
        rt = np.array([r[i] for i in ids])
        rows["R (Pipeline B Ridge)"].append(m(rt, tt)); rows["H (base paper)"].append(m(ht, tt)); rows["B+ = (R+H)/2"].append(m((rt + ht) / 2, tt))
    out[split] = {k: {mk: (round(float(np.mean([x[mk] for x in v])), 4), round(float(np.std([x[mk] for x in v])), 4)) for mk in v[0]}
                  for k, v in rows.items()}
    out[split + "_per_seed_Bplus"] = [{k: round(float(v), 4) for k, v in x.items()} for x in rows["B+ = (R+H)/2"]]
    print(f"\n== {split.upper()} (n = {len(ids)}), mean ± SD over 5 seeds")
    for k, v in out[split].items():
        print(f"{k:22s} " + "  ".join(f"{mk} {a:.3f}±{b:.3f}" for mk, (a, b) in v.items()))
json.dump(out, open("results/bplus_results.json", "w"), indent=1)
