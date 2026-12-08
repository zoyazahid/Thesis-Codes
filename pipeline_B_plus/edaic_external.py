"""External validation of Pipeline B+ on E-DAIC (AVEC 2019), participants 600-718 only (not in DAIC-WOZ).

Nothing is trained or tuned on E-DAIC. Everything comes from DAIC-WOZ:
  R  = Ridge(alpha=10) on all-mpnet-base-v2 session-mean embeddings, fitted on the 142 DAIC-WOZ train+dev sessions
  H  = base-paper hierarchical model (participant only, frozen encoder), the 5 saved seeds from results/participant_only_frozen_saved
  B+ = (R + H) / 2, depressed if >= 10 (rule fixed before the external run)

Usage (licensed E-DAIC copy from USC, unpacked anywhere):
  python3 edaic_external.py --edaic_dir /path/to/E-DAIC
Expected files (searched recursively): <id>_Transcript.csv (columns include Text) and label CSVs with
Participant_ID + PHQ_Score (or PHQ_8Total / PHQ8_Score).
--min_id 600 keeps only participants that are not in DAIC-WOZ (default). --smoke uses DAIC-WOZ files for a pipeline check.
"""
import argparse, glob, json, math, os, re, sys, copy
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import f1_score, roc_auc_score, mean_absolute_error, mean_squared_error, confusion_matrix
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from paths import FEATURE_CACHE
import depression as D
from hdsc.modules import SentenceLevelEncoder, ClassificationHead

ap = argparse.ArgumentParser()
ap.add_argument("--edaic_dir", required=True)
ap.add_argument("--min_id", type=int, default=600)
ap.add_argument("--models", default="results/participant_only_frozen_saved")
ap.add_argument("--out", default="results/edaic_external.json")
ap.add_argument("--smoke", action="store_true", help="read DAIC-WOZ style transcripts (speaker column) for a self-check")
args = ap.parse_args()
torch.set_num_threads(int(os.environ.get("NT", "4")))
ENC = "sentence-transformers/all-distilroberta-v1"

# ---------------- data
def read_turns(path):
    df = pd.read_csv(path, sep=None, engine="python", encoding_errors="replace")
    cols = {c.lower(): c for c in df.columns}
    if "speaker" in cols:                                   # DAIC-WOZ format (smoke test)
        df = df[df[cols["speaker"]] == "Participant"]; txt = df[cols["value"]]
    else:                                                    # E-DAIC: ASR transcript of the participant
        txt = df[cols["text"]]
    return [str(t) for t in txt if isinstance(t, str) and t.strip()]

def labels():
    out = {}
    for f in glob.glob(os.path.join(args.edaic_dir, "**", "*.csv"), recursive=True):
        if re.search(r"transcript|openface|egemaps|mfcc|densenet|vgg|boaw", f, re.I): continue
        try: df = pd.read_csv(f)
        except Exception: continue
        idc = next((c for c in df.columns if c.lower() in ("participant_id", "participant")), None)
        sc = next((c for c in df.columns if c.lower().replace("_", "") in ("phqscore", "phq8total", "phq8score")), None)
        if idc and sc:
            for i, s in zip(df[idc], df[sc]):
                if pd.notna(s): out[int(i)] = int(s)
    return out

files = {int(re.match(r"(\d+)_", os.path.basename(f)).group(1)): f
         for f in glob.glob(os.path.join(args.edaic_dir, "**", "*_Transcript*.csv"), recursive=True)
         + glob.glob(os.path.join(args.edaic_dir, "**", "*_TRANSCRIPT*.csv"), recursive=True)}
lab = labels()
ids = sorted(i for i in files if i >= args.min_id and i in lab)
assert ids, f"no sessions found (transcripts {len(files)}, labels {len(lab)})"
turns = {i: read_turns(files[i]) for i in ids}
ids = [i for i in ids if turns[i]]
y = np.array([lab[i] for i in ids]); yb = (y >= 10).astype(int)
print(f"E-DAIC external set: {len(ids)} participants (ids {ids[0]}-{ids[-1]}), depressed {yb.sum()}", flush=True)

# ---------------- R: Ridge fitted on DAIC-WOZ train+dev, exactly as in ridge_preds.py
C = str(FEATURE_CACHE) + "/"
emb = pd.concat([pd.read_parquet(C + "emb_traindev.parquet")[lambda d: ~d.session_id.isin(pd.read_parquet(C + "emb_test.parquet").session_id)],
                 pd.read_parquet(C + "emb_test.parquet")])
cols = [c for c in emb.columns if c.startswith("emb_")]
trdv = pd.concat([pd.read_csv("data/train_split_Depression_AVEC2017.csv"), pd.read_csv("data/dev_split_Depression_AVEC2017.csv")])
TR = emb.merge(trdv[["Participant_ID", "PHQ8_Score"]].rename(columns={"Participant_ID": "session_id"}), on="session_id")
ridge = Pipeline([("pre", D.preprocessor(cols)), ("reg", Ridge(alpha=10.0))]).fit(TR[cols], TR.PHQ8_Score)
from sentence_transformers import SentenceTransformer
st = SentenceTransformer(D.EMB_MODEL, device="cpu")
E = np.vstack([st.encode(turns[i], batch_size=64, normalize_embeddings=True).mean(0) for i in ids])
R = ridge.predict(pd.DataFrame(E, columns=cols))

# ---------------- H: saved base-paper models
tok = AutoTokenizer.from_pretrained(ENC); enc = AutoModel.from_pretrained(ENC).eval()
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer5 = copy.deepcopy(enc.encoder.layer[5])
        self.sent = SentenceLevelEncoder(768, 300, 1, 0.5, "hierarchical", True, True)
        self.head = ClassificationHead(600, 0.5, 8)
    def forward(self, pooled):
        x = pooled.unsqueeze(0); lens = torch.tensor([pooled.size(0)])
        h0 = torch.zeros(2, 1, 300); c0 = torch.zeros(2, 1, 300)
        return self.head(self.sent(x, lens, h0, c0, torch.device("cpu"), pooling="mean")[0])

@torch.no_grad()
def pooled_turns(texts, layer5):
    """layer-4 states (cached path in training) -> layer 5 -> mean pooling, identical maths to train_eval.py."""
    out = []
    for k in range(0, len(texts), 64):
        b = tok(texts[k:k + 64], truncation=True, max_length=512, padding=True, return_tensors="pt")
        h4 = enc(**b, output_hidden_states=True).hidden_states[5].half().float()   # training used fp16-cached states
        m = b["attention_mask"].float()
        ext = (1.0 - m)[:, None, None, :] * torch.finfo(torch.float32).min
        h = layer5(h4, attention_mask=ext); h = h[0] if isinstance(h, tuple) else h
        out.append((h * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1e-9))
    return torch.cat(out)

paths = sorted(glob.glob(os.path.join(args.models, "model_seed*.pt")))
assert len(paths) == 5, f"{len(paths)} saved models"
H = []
for p in paths:
    mdl = Model(); mdl.load_state_dict(torch.load(p)); mdl.eval()
    with torch.no_grad():
        H.append(np.array([float(mdl(pooled_turns(turns[i], mdl.layer5)).sum()) for i in ids]))
    print("scored", p, flush=True)

# ---------------- metrics
def m(pred):
    pb = (pred >= 10).astype(int)
    return {"f1_depressed": f1_score(yb, pb, zero_division=0), "macro_f1": f1_score(yb, pb, average="macro"),
            "accuracy": float((pb == yb).mean()), "auc": roc_auc_score(yb, pred) if 0 < yb.sum() < len(yb) else float("nan"),
            "mae": mean_absolute_error(y, pred), "rmse": math.sqrt(mean_squared_error(y, pred)),
            "recall": float(pb[yb == 1].mean()) if yb.sum() else float("nan"),
            "precision": float(yb[pb == 1].mean()) if pb.sum() else 0.0}
rows = {"R (Pipeline B Ridge)": [m(R)] * 5, "H (base paper)": [m(h) for h in H], "B+ = (R+H)/2": [m((R + h) / 2) for h in H]}
res = {k: {mk: (round(float(np.mean([x[mk] for x in v])), 4), round(float(np.std([x[mk] for x in v])), 4)) for mk in v[0]} for k, v in rows.items()}
rng = np.random.default_rng(0); diffs = {"B+ - R": [], "B+ - H": []}
for _ in range(2000):
    idx = rng.integers(0, len(y), len(y))
    if yb[idx].sum() in (0, len(idx)): continue
    s = rng.integers(5); b = (R + H[s]) / 2
    f = lambda p: f1_score(yb[idx], (p[idx] >= 10).astype(int), average="macro")
    diffs["B+ - R"].append(f(b) - f(R)); diffs["B+ - H"].append(f(b) - f(H[s]))
res["bootstrap_macroF1_diff_95CI"] = {k: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)] for k, v in diffs.items()}
res["n"] = len(ids); res["n_depressed"] = int(yb.sum()); res["ids"] = ids
res["per_session"] = {"true": y.tolist(), "R": R.tolist(), "H": [h.tolist() for h in H]}
json.dump(res, open(args.out, "w"), indent=1)
print(f"\n== External E-DAIC (n = {len(ids)}, depressed {yb.sum()}), mean ± SD over 5 seeds")
for k, v in res.items():
    if isinstance(v, dict) and "mae" in v: print(f"{k:22s} " + "  ".join(f"{mk} {a:.3f}±{b:.3f}" for mk, (a, b) in v.items()))
print("paired bootstrap 95% CI of macro-F1 difference:", res["bootstrap_macroF1_diff_95CI"])
