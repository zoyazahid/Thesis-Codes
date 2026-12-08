"""Faithful GPU reproduction of Milintsevich, Sirts & Dias (2023, Brain Informatics 10:4).

Same as the authors' train.py / config.toml / paper:
  * all-distilroberta-v1 word encoder; embeddings + layers 0-4 frozen, layer 5 trainable; frozen layers keep
    dropout active in training mode (as in the original code); mean pooling per turn
  * authors' SentenceLevelEncoder (BiLSTM 300, hierarchical attention) + ClassificationHead (dropout 0.5), 8 outputs
  * authors' MultiLabelLoss (Smooth L1, no regularisation), AdamW lr 3e-5, linear schedule with 5 warm-up steps, batch 2
  * 200 epochs, checkpoint with the highest development micro-F1 (binary, sum of items >= 10), ties -> lower dev MAE
  * five seeds; test metrics reported per seed and as mean +- SD
Turns are padded dynamically instead of to 512 tokens: with the attention mask this gives the same turn embeddings.
Usage (Colab GPU):  python train_eval_full_gpu.py --variant with_ellie   (then --variant participant_only)
"""
import argparse, json, math, os, random, time
import numpy as np, torch, torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, roc_auc_score, mean_absolute_error, mean_squared_error
from hdsc.modules import SentenceLevelEncoder, ClassificationHead
from hdsc.losses import MultiLabelLoss

ap = argparse.ArgumentParser()
ap.add_argument("--variant", choices=["with_ellie", "participant_only"], required=True)
ap.add_argument("--epochs", type=int, default=200)
ap.add_argument("--seeds", type=str, default="0,1,2,3,4")
ap.add_argument("--debug", action="store_true", help="tiny smoke test")
args = ap.parse_args()
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MODEL = "sentence-transformers/all-distilroberta-v1"
OUT = f"results_gpu/{args.variant}"; os.makedirs(OUT, exist_ok=True)
tok = AutoTokenizer.from_pretrained(MODEL)
raw = json.load(open(f"turns/{args.variant}.json"))
if args.debug: raw = {s: v[:4] if s != "test" else v[:6] for s, v in raw.items()}
data = {s: [{**d, "enc": tok(d["turns"], truncation=True, max_length=512)} for d in raw[s]] for s in raw}

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(MODEL)
        frozen = ["embeddings", "0", "1", "2", "3", "4"]                     # authors' encoder_layers_to_freeze
        for n, p in self.encoder.named_parameters():
            if any(f in n for f in frozen): p.requires_grad_(False)
        self.sent = SentenceLevelEncoder(768, 300, 1, 0.5, "hierarchical", True, True)
        self.head = ClassificationHead(600, 0.5, 8)

    def turn_emb(self, enc):
        ids, att = enc["input_ids"], enc["attention_mask"]
        order = sorted(range(len(ids)), key=lambda i: len(ids[i])); out = [None] * len(ids)
        for i in range(0, len(order), 64):
            idx = order[i:i + 64]
            x = pad_sequence([torch.tensor(ids[j]) for j in idx], batch_first=True, padding_value=tok.pad_token_id).to(DEV)
            m = pad_sequence([torch.tensor(att[j]) for j in idx], batch_first=True).to(DEV)
            h = self.encoder(input_ids=x, attention_mask=m).last_hidden_state
            mf = m.unsqueeze(-1).float()
            pooled = (h * mf).sum(1) / mf.sum(1).clamp(min=1e-9)
            for k, j in enumerate(idx): out[j] = pooled[k]
        return torch.stack(out)

    def forward(self, batch):
        embs = [self.turn_emb(b["enc"]) for b in batch]
        lens = torch.tensor([e.size(0) for e in embs])
        x = pad_sequence(embs, batch_first=True)
        h0 = torch.zeros(2, len(batch), 300, device=DEV); c0 = torch.zeros(2, len(batch), 300, device=DEV)
        hidden = self.sent(x, lens, h0, c0, torch.device(DEV), pooling="mean")[0]
        return self.head(hidden)

def metrics(pred, totals):
    s = pred.sum(1); yb = (totals >= 10).astype(int); pb = (s >= 10).astype(int)
    return {"f1_depressed": f1_score(yb, pb, zero_division=0), "macro_f1": f1_score(yb, pb, average="macro"),
            "micro_f1": f1_score(yb, pb, average="micro"), "mae": mean_absolute_error(totals, s),
            "rmse": math.sqrt(mean_squared_error(totals, s)), "auc": roc_auc_score(yb, s)}

@torch.no_grad()
def predict(model, split):
    model.eval(); return np.vstack([model([b]).float().cpu().numpy() for b in data[split]])

totals = {s: np.array([b["total"] for b in data[s]]) for s in data}
res = []
for seed in [int(x) for x in args.seeds.split(",")]:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model = Model().to(DEV)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-5)
    spe = math.ceil(len(data["train"]) / 2)
    sched = get_linear_schedule_with_warmup(opt, 5, spe * args.epochs)
    loss_fn = MultiLabelLoss(regularization=False, l=0.1)
    best, best_state, best_ep, t0, log = (-1, 1e9), None, -1, time.time(), []
    for ep in range(args.epochs):
        model.train(); idx = list(range(len(data["train"]))); random.shuffle(idx)
        for i in range(0, len(idx), 2):
            b = [data["train"][j] for j in idx[i:i + 2]]
            y = torch.tensor([x["items"] for x in b], dtype=torch.float, device=DEV)
            loss = loss_fn(model(b), y, y.sum(1))[0]
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        dv = metrics(predict(model, "dev"), totals["dev"]); log.append({"epoch": ep + 1, **dv})
        if (dv["micro_f1"], -dv["mae"]) > (best[0], -best[1]):
            best, best_ep = (dv["micro_f1"], dv["mae"]), ep + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if (ep + 1) % 20 == 0: print(f"seed {seed} epoch {ep+1} dev {dv} ({(time.time()-t0)/60:.1f} min)", flush=True)
    model.load_state_dict(best_state)
    te = {k: round(float(v), 4) for k, v in metrics(predict(model, "test"), totals["test"]).items()}
    rec = {"seed": seed, "best_epoch": best_ep, "dev_micro_f1": best[0], "dev_mae": best[1], "test": te}
    print(json.dumps(rec), flush=True); res.append(rec)
    json.dump({"rec": rec, "log": log}, open(f"{OUT}/seed{seed}.json", "w"), indent=1)
summ = {k: {"mean": round(float(np.mean([r["test"][k] for r in res])), 4), "std": round(float(np.std([r["test"][k] for r in res])), 4)} for k in res[0]["test"]}
json.dump({"variant": args.variant, "seeds": res, "test_mean_std": summ}, open(f"{OUT}/summary.json", "w"), indent=1)
print("TEST mean over seeds:", json.dumps(summ))
