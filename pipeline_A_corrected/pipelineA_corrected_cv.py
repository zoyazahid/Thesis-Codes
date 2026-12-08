"""Pipeline A design evaluated without leakage (thesis Section 4.3, Table 36).

Pipeline A fused text emotion features with facial action units (AUs), balanced the classes with
SMOTE and used a soft-voting ensemble. Its reported F1 of 0.82 came from applying SMOTE to all
sessions before cross-validation. Here the same design is evaluated with every preprocessing step
(scaling, SMOTE) fitted inside the training folds only, on all 189 DAIC-WOZ sessions:

  * single stratified 5-fold CV  -> the number compared with Hamza-Cherif & Settouti (2026)
  * 5 x 5 repeated stratified CV -> a more stable estimate

A logistic-regression variant is reported as well. Run from this folder; it reuses the cached
emotion features of Pipeline B and downloads the AU table and labels (HF_TOKEN must be set).
"""
import json
import os
import sys
from pathlib import Path

import pandas as pd
from sklearn.ensemble import VotingClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_validate

PIPELINE_B = Path(__file__).resolve().parent.parent / "pipeline_B"
OUT = Path(__file__).resolve().parent.parent / "results" / "pipelineA_corrected.json"
sys.path.insert(0, str(PIPELINE_B))
os.chdir(PIPELINE_B)                     # depression.py keeps its caches in pipeline_B/data_cache
import depression as D

utt_tr, utt_te, lab_tr, lab_te, au = D.load_data()
emotion = pd.concat([D.emotion_features(utt_tr, "traindev"), D.emotion_features(utt_te, "test")]).drop_duplicates("session_id")

au_cols = [c for c in au.columns if c.endswith("_mean") or c.endswith("_std")]
au = au[["session_id"] + au_cols].rename(columns={c: "au_" + c for c in au_cols})

labels = pd.concat([lab_tr[["session_id", "PHQ8_Binary"]], lab_te[["session_id", "PHQ8_Binary"]]]).drop_duplicates("session_id")
data = labels.merge(emotion, on="session_id").merge(au, on="session_id")
y = data.PHQ8_Binary.astype(int).values
features = [c for c in data.columns if c.startswith(("emo_", "au_"))]
print(f"{len(data)} sessions ({y.sum()} depressed), {len(features)} features")

classifiers = D.classifiers()
lr, svm, rf = classifiers["LR"][0], classifiers["SVM-RBF"][0], classifiers["RF"][0]
models = {
    "SMOTE + soft voting (Pipeline A design)": D.make_model(features, VotingClassifier([("lr", lr), ("svm", svm), ("rf", rf)], voting="soft"), True),
    "SMOTE + logistic regression": D.make_model(features, *classifiers["LR+SMOTE"]),
}
schemes = {
    "5-fold": StratifiedKFold(5, shuffle=True, random_state=D.SEED),
    "5x5 repeated": RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=D.SEED),
}
scoring = {"macro_f1": "f1_macro", "f1": "f1", "balanced_acc": "balanced_accuracy", "auc": "roc_auc"}

results = {}
for scheme_name, cv in schemes.items():
    for model_name, model in models.items():
        r = cross_validate(model, data[features], y, cv=cv, scoring=scoring, n_jobs=-1)
        key = f"{scheme_name} | {model_name}"
        results[key] = {m: [round(r[f"test_{m}"].mean(), 3), round(r[f"test_{m}"].std(), 3)] for m in scoring}
        print(key.ljust(52), "  ".join(f"{m} {a:.3f}±{s:.3f}" for m, (a, s) in results[key].items()))

OUT.parent.mkdir(exist_ok=True)
json.dump(results, open(OUT, "w"), indent=1)
print("saved", OUT)
