"""5-fold internal confirmation of Pipeline B+ on DAIC-WOZ (rules in thesis_help/pipelineB_plus/PREREGISTRATION_5fold.md)."""
import argparse, json, math, os, random, sys, copy, time
import numpy as np, pandas as pd, torch
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModel, get_linear_schedule_with_warmup
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import f1_score, roc_auc_score, mean_absolute_error
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from paths import FEATURE_CACHE
import depression as D
from hdsc.modules import SentenceLevelEncoder, ClassificationHead
from hdsc.losses import MultiLabelLoss

ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=200); ap.add_argument("--folds", default="0,1,2,3,4")
ap.add_argument("--out", default="results/cv5"); args = ap.parse_args()
torch.set_num_threads(int(os.environ.get("NT", "4"))); os.makedirs(args.out, exist_ok=True)

# ---------- sessions (participant-only cache) and pooled turn embeddings through the frozen layer 5
data = [b for s in ["train", "dev", "test"] for b in torch.load(f"cache/participant_only/{s}.pt")]
layer5 = copy.deepcopy(AutoModel.from_pretrained("sentence-transformers/all-distilroberta-v1").encoder.layer[5]).eval()
@torch.no_grad()
def pooled(states, lens):                      # identical maths to train_eval.py (turn_embeddings, eval mode)
    order = sorted(range(len(lens)), key=lambda i: lens[i]); out = [None] * len(lens)
    for i in range(0, len(order), 96):
        idx = order[i:i + 96]; x = pad_sequence([states[j].float() for j in idx], batch_first=True)
        m = torch.zeros(x.shape[:2])
        for k, j in enumerate(idx): m[k, :lens[j]] = 1
        h = layer5(x, attention_mask=(1.0 - m)[:, None, None, :] * torch.finfo(torch.float32).min); h = h[0] if isinstance(h, tuple) else h
        p = (h * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1e-9)
        for k, j in enumerate(idx): out[j] = p[k]
    return torch.stack(out)
t0 = time.time()
for b in data: b["pooled"] = pooled(b["states"], b["lens"]); del b["states"]
print(f"pooled {len(data)} sessions in {(time.time()-t0)/60:.1f} min", flush=True)
ids = np.array([b["id"] for b in data]); tot = np.array([b["total"] for b in data]); yb = (tot >= 10).astype(int)
has_items = np.array([b["items"] is not None for b in data])

# ---------- R inputs: thesis session-mean embeddings
C = str(FEATURE_CACHE) + "/"
emb = pd.concat([pd.read_parquet(C + "emb_traindev.parquet")[lambda d: ~d.session_id.isin(pd.read_parquet(C + "emb_test.parquet").session_id)],
                 pd.read_parquet(C + "emb_test.parquet")]).set_index("session_id")
cols = [c for c in emb.columns if c.startswith("emb_")]

class Head(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.sent = SentenceLevelEncoder(768, 300, 1, 0.5, "hierarchical", True, True); self.head = ClassificationHead(600, 0.5, 8)
    def forward(self, batch):
        e = [b["pooled"] for b in batch]; lens = torch.tensor([x.size(0) for x in e]); x = pad_sequence(e, batch_first=True)
        h0 = torch.zeros(2, len(batch), 300); c0 = torch.zeros(2, len(batch), 300)
        return self.head(self.sent(x, lens, h0, c0, torch.device("cpu"), pooling="mean")[0])
@torch.no_grad()
def predict(model, idx): model.eval(); return np.array([float(model([data[i]]).sum()) for i in idx])

def train_H(tr, va, seed=0):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = Head(); opt = torch.optim.AdamW(model.parameters(), lr=3e-5); spe = math.ceil(len(tr) / 2)
    sched = get_linear_schedule_with_warmup(opt, 5, spe * args.epochs); loss_fn = MultiLabelLoss(regularization=False, l=0.1)
    best, state = (-1, 1e9), None
    for ep in range(args.epochs):
        model.train(); order = list(tr); random.shuffle(order)
        for i in range(0, len(order), 2):
            batch = [data[j] for j in order[i:i + 2]]; y = torch.tensor([b["items"] for b in batch], dtype=torch.float)
            loss = loss_fn(model(batch), y, y.sum(1))[0]; opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        pv = predict(model, va); key = (f1_score(yb[va], (pv >= 10).astype(int), average="micro"), -mean_absolute_error(tot[va], pv))
        if key > (best[0], -best[1]): best = (key[0], -key[1]); state = {k: v.clone() for k, v in model.state_dict().items()}; best_ep = ep + 1
    model.load_state_dict(state); return model, best_ep

def met(pred, idx):
    pb = (pred >= 10).astype(int); t = yb[idx]
    return {"f1": f1_score(t, pb, zero_division=0), "macro_f1": f1_score(t, pb, average="macro"), "accuracy": float((pb == t).mean()),
            "auc": roc_auc_score(t, pred), "mae": mean_absolute_error(tot[idx], pred)}

skf = StratifiedKFold(5, shuffle=True, random_state=2026)
for k, (pool, te) in enumerate(skf.split(ids, yb)):
    if str(k) not in args.folds.split(","): continue
    t0 = time.time()
    trH_all = pool[has_items[pool]]
    trH, vaH = train_test_split(trH_all, test_size=0.2, stratify=yb[trH_all], random_state=2026)
    ridge = Pipeline([("pre", D.preprocessor(cols)), ("reg", Ridge(alpha=10.0))]).fit(emb.loc[ids[pool], cols], tot[pool])
    R = ridge.predict(emb.loc[ids[te], cols])
    model, best_ep = train_H(trH, vaH); H = predict(model, te); B = (R + H) / 2
    rec = {"fold": k, "n_test": len(te), "n_test_depressed": int(yb[te].sum()), "n_train_H": len(trH), "n_val_H": len(vaH), "n_train_R": len(pool),
           "best_epoch": best_ep, "R": met(R, te), "H": met(H, te), "B+": met(B, te), "minutes": round((time.time() - t0) / 60, 1),
           "ids": ids[te].tolist(), "true": tot[te].tolist(), "pred_R": R.tolist(), "pred_H": H.tolist()}
    json.dump(rec, open(f"{args.out}/fold{k}.json", "w"), indent=1)
    print(json.dumps({x: rec[x] for x in ["fold", "n_test", "best_epoch", "R", "H", "B+", "minutes"]}), flush=True)
