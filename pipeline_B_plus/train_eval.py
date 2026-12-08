"""Train + evaluate the Milintsevich et al. (2023) symptom-prediction model on cached layer-4 states.

Faithful to the authors' code/paper:
  * encoder all-distilroberta-v1; embeddings + layers 0-4 frozen (cached), layer 5 trainable, mean pooling
  * their SentenceLevelEncoder (BiLSTM 300, bidirectional, hierarchical attention) and ClassificationHead
    (Linear-LeakyReLU-LayerNorm-Linear, dropout 0.5), 8 regression outputs (PHQ-8 items)
  * their MultiLabelLoss (Smooth L1, regularization off as in config.toml)
  * AdamW lr 3e-5, linear schedule with 5 warm-up steps, batch size 2
  * checkpoint chosen by the highest development micro-F1 of the binary label (sum >= 10), as stated in the paper;
    ties broken by the lower development MAE
  * five seeds, test metrics averaged over seeds (paper Table 2 protocol)
Known deviations (documented in the report):
  * dropout inside the frozen layers 0-4 is not applied (states computed once in eval mode)
  * --freeze_all trains with layer 5 frozen too (only used if full training is too slow on CPU)
"""
import argparse, json, math, os, random, time, copy
import numpy as np, torch, torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModel, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, roc_auc_score, mean_absolute_error, mean_squared_error
from hdsc.modules import SentenceLevelEncoder, ClassificationHead
from hdsc.losses import MultiLabelLoss

ap = argparse.ArgumentParser()
ap.add_argument("--variant", choices=["with_ellie", "participant_only"], required=True)
ap.add_argument("--epochs", type=int, default=200)
ap.add_argument("--seeds", type=str, default="0,1,2,3,4")
ap.add_argument("--freeze_all", action="store_true")
ap.add_argument("--max_steps_timing", type=int, default=0)
args = ap.parse_args()
torch.set_num_threads(int(os.environ.get("NT", "4")))
MODEL = "sentence-transformers/all-distilroberta-v1"
OUT = f"results/{args.variant}{'_frozen' if args.freeze_all else ''}{os.environ.get('OUT_SUFFIX', '')}"
os.makedirs(OUT, exist_ok=True)

data = {s: torch.load(f"cache/{args.variant}/{s}.pt") for s in ["train", "dev", "test"]}

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        base = AutoModel.from_pretrained(MODEL)
        self.layer5 = copy.deepcopy(base.encoder.layer[5])
        self.trainable5 = not args.freeze_all
        self.layer5.requires_grad_(self.trainable5)
        self.sent = SentenceLevelEncoder(768, 300, 1, 0.5, "hierarchical", True, True)
        self.head = ClassificationHead(600, 0.5, 8)

    def turn_embeddings(self, states, lens):
        """Layer 5 over every turn, then mean pooling over its tokens (authors' mean_pooling)."""
        order = sorted(range(len(lens)), key=lambda i: lens[i])
        out = [None] * len(lens)
        for i in range(0, len(order), 96):                        # bucket by length: identical maths, less padding
            idx = order[i:i + 96]
            x = pad_sequence([states[j].float() for j in idx], batch_first=True)
            m = torch.zeros(x.shape[:2])
            for k, j in enumerate(idx): m[k, :lens[j]] = 1
            ext = (1.0 - m)[:, None, None, :] * torch.finfo(torch.float32).min
            with torch.set_grad_enabled(self.trainable5 and self.training):
                h = self.layer5(x, attention_mask=ext)
                h = h[0] if isinstance(h, tuple) else h
            pooled = (h * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1e-9)
            for k, j in enumerate(idx): out[j] = pooled[k]
        return torch.stack(out)

    def forward(self, batch):
        if not self.trainable5:                                   # layer 5 frozen: pooled turn embeddings are fixed
            embs = []
            for b in batch:
                if "_pooled" not in b:
                    with torch.no_grad():
                        was = self.training; self.eval(); b["_pooled"] = self.turn_embeddings(b["states"], b["lens"]); self.train(was)
                embs.append(b["_pooled"])
        else:
            embs = [self.turn_embeddings(b["states"], b["lens"]) for b in batch]
        lens = torch.tensor([e.size(0) for e in embs])
        x = pad_sequence(embs, batch_first=True)
        h0 = torch.zeros(2, len(batch), 300); c0 = torch.zeros(2, len(batch), 300)
        hidden, _, _, _, _ = self.sent(x, lens, h0, c0, torch.device("cpu"), pooling="mean")
        return self.head(hidden)

def metrics(pred_items, totals):
    s = pred_items.sum(1); yb = (totals >= 10).astype(int); pb = (s >= 10).astype(int)
    return {"f1_depressed": f1_score(yb, pb, zero_division=0), "macro_f1": f1_score(yb, pb, average="macro"),
            "micro_f1": f1_score(yb, pb, average="micro"), "mae": mean_absolute_error(totals, s),
            "rmse": math.sqrt(mean_squared_error(totals, s)),
            "auc": roc_auc_score(yb, s) if 0 < yb.sum() < len(yb) else float("nan")}

@torch.no_grad()
def predict(model, split):
    model.eval()
    return np.vstack([model([b]).numpy() for b in data[split]])

totals = {s: np.array([b["total"] for b in data[s]]) for s in data}
all_seed = []
for seed in [int(x) for x in args.seeds.split(",")]:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = Model()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=3e-5)
    steps_per_epoch = math.ceil(len(data["train"]) / 2)
    sched = get_linear_schedule_with_warmup(opt, 5, steps_per_epoch * args.epochs)
    loss_fn = MultiLabelLoss(regularization=False, l=0.1)
    best = (-1, float("inf")); best_state = None; best_epoch = -1; log = []
    t0 = time.time(); step = 0
    for ep in range(args.epochs):
        model.train()
        idx = list(range(len(data["train"]))); random.shuffle(idx)
        for i in range(0, len(idx), 2):
            batch = [data["train"][j] for j in idx[i:i + 2]]
            y = torch.tensor([b["items"] for b in batch], dtype=torch.float)
            pred = model(batch)
            loss, _, _ = loss_fn(pred, y, y.sum(1))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); step += 1
            if args.max_steps_timing and step >= args.max_steps_timing:
                print(f"timing: {(time.time()-t0)/step:.3f} s/step; est. {(time.time()-t0)/step*steps_per_epoch*args.epochs/3600:.2f} h per seed")
                raise SystemExit
        dv = metrics(predict(model, "dev"), totals["dev"])
        log.append({"epoch": ep + 1, **{k: round(v, 4) for k, v in dv.items()}})
        if (dv["micro_f1"], -dv["mae"]) > (best[0], -best[1]):
            best = (dv["micro_f1"], dv["mae"]); best_epoch = ep + 1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    if os.environ.get("SAVE_MODEL"): torch.save(best_state, f"{OUT}/model_seed{seed}.pt")
    pdev, pte = predict(model, "dev"), predict(model, "test")
    json.dump({s_: {"ids": [b["id"] for b in data[s_]], "pred_total": p.sum(1).tolist(), "true_total": totals[s_].tolist()}
               for s_, p in [("dev", pdev), ("test", pte)]}, open(f"{OUT}/preds_seed{seed}.json", "w"))
    te = metrics(pte, totals["test"])
    rec = {"seed": seed, "best_epoch": best_epoch, "dev_micro_f1": best[0], "dev_mae": best[1],
           "test": {k: round(v, 4) for k, v in te.items()}, "minutes": round((time.time() - t0) / 60, 1)}
    print(json.dumps(rec), flush=True)
    all_seed.append(rec)
    json.dump({"seeds": all_seed, f"log_seed{seed}": log}, open(f"{OUT}/seed{seed}.json", "w"), indent=1)

summary = {k: {"mean": round(float(np.mean([r["test"][k] for r in all_seed])), 4),
               "std": round(float(np.std([r["test"][k] for r in all_seed])), 4)} for k in all_seed[0]["test"]}
json.dump({"variant": args.variant, "freeze_all": args.freeze_all, "epochs": args.epochs,
           "seeds": all_seed, "test_mean_std": summary}, open(f"{OUT}/summary.json", "w"), indent=1)
print("TEST mean over seeds:", json.dumps(summary))
