"""Pipeline B severity component R: Ridge(alpha=10) on sentence embeddings, exactly as in the thesis code.
dev predictions: fit on the 107 AVEC train sessions; test predictions: fit on the 142 train+dev sessions (thesis setup)."""
import sys, json, numpy as np, pandas as pd
from paths import FEATURE_CACHE
import depression as D
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
C = str(FEATURE_CACHE) + "/"
emb = pd.concat([pd.read_parquet(C + "emb_traindev.parquet")[lambda d: ~d.session_id.isin(pd.read_parquet(C + "emb_test.parquet").session_id)], pd.read_parquet(C + "emb_test.parquet")])  # traindev file also holds the test sessions
cols = [c for c in emb.columns if c.startswith("emb_")]
tr = pd.read_csv("data/train_split_Depression_AVEC2017.csv"); dv = pd.read_csv("data/dev_split_Depression_AVEC2017.csv")
te = pd.read_csv("data/full_test_split.csv").rename(columns={"PHQ_Score": "PHQ8_Score"})
lab = lambda df: emb.merge(df[["Participant_ID", "PHQ8_Score"]].rename(columns={"Participant_ID": "session_id"}), on="session_id")  # keep embedding-file row order (as in the thesis code; PCA solver is order-sensitive)
TR, DV, TE = lab(tr), lab(dv), lab(te)
fit = lambda X: Pipeline([("pre", D.preprocessor(cols)), ("reg", Ridge(alpha=10.0))]).fit(X[cols], X.PHQ8_Score)
out = {"dev": {"ids": DV.session_id.tolist(), "pred_total": fit(TR).predict(DV[cols]).tolist(), "true_total": DV.PHQ8_Score.tolist()},
       "test": {"ids": TE.session_id.tolist(), "pred_total": fit(lab(pd.concat([tr, dv]))).predict(TE[cols]).tolist(), "true_total": TE.PHQ8_Score.tolist()}}
json.dump(out, open("results/ridge_preds.json", "w"))
print({k: len(v["ids"]) for k, v in out.items()}, "train n =", len(TR), "train+dev n =", len(TR) + len(DV))
