"""Reproduction of Milintsevich, Sirts & Dias (2023, Brain Informatics 10:4) on the official AVEC 2017 splits.

Step 1: build the interview turns exactly as the authors' prepare_data.py does
        (variant "with_ellie": every transcript line, Ellie lines "(...)" unwrapped as in their code;
         variant "participant_only": participant lines only, as in this thesis).
Step 2: the authors freeze the embeddings and transformer layers 0-4 of all-distilroberta-v1
        (config.toml: encoder_layers_to_freeze = [["embeddings"], [0,1,2,3,4]]) and train layer 5 + BiLSTM + head.
        Frozen layers are deterministic in eval mode, so their outputs are computed once and cached here.
Outputs: cache/<variant>/<split>.pt with per-interview hidden states after layer 4, attention masks and labels.
"""
import csv, re, sys, os
import torch, pandas as pd
from transformers import AutoTokenizer, AutoModel

D = "data"
MODEL = "sentence-transformers/all-distilroberta-v1"
ELLIE_LINE = re.compile(r"\((.+)\)")
torch.set_num_threads(4)

def labels_trdev(path):
    df = pd.read_csv(path)
    items = ["PHQ8_NoInterest", "PHQ8_Depressed", "PHQ8_Sleep", "PHQ8_Tired", "PHQ8_Appetite",
             "PHQ8_Failure", "PHQ8_Concentrating", "PHQ8_Moving"]
    df = df[~df.Participant_ID.isin([451, 458])]            # excluded by the authors ("broken interviews")
    df = df.dropna(subset=items)                             # authors' read_labels skips rows with a missing item (session 319)
    return {int(r.Participant_ID): ([int(r[c]) for c in items], int(r.PHQ8_Score)) for _, r in df.iterrows()}

def labels_test():
    df = pd.read_csv(f"{D}/full_test_split.csv")             # official test labels: total and binary only
    return {int(r.Participant_ID): (None, int(r.PHQ_Score)) for _, r in df.iterrows()}

def turns(pid, variant):
    out = []
    with open(f"{D}/transcripts/{pid}_TRANSCRIPT.csv", encoding="utf-8", errors="replace") as f:  # one file has a stray non-UTF-8 byte
        rd = csv.reader(f, delimiter="\t"); next(rd, None)
        for row in rd:
            if not row or len(row) < 4: continue
            spk, txt = row[2], row[3]
            if variant == "participant_only" and spk != "Participant": continue
            if spk == "Ellie" and ELLIE_LINE.findall(txt):      # identical to the authors' prepare_data.py
                txt = ELLIE_LINE.findall(txt)[0]
            out.append(txt)
    return out

tok = AutoTokenizer.from_pretrained(MODEL)
enc = AutoModel.from_pretrained(MODEL).eval()

@torch.no_grad()
def layer4_states(texts):
    """Hidden states after transformer layer 4 (input to the trainable layer 5), dynamic padding per chunk."""
    states, masks = [], []
    for i in range(0, len(texts), 64):
        b = tok(texts[i:i + 64], truncation=True, max_length=512, padding=True, return_tensors="pt")
        hs = enc(**b, output_hidden_states=True).hidden_states   # [emb, l0, ..., l5]
        h4 = hs[5]                                                # output of layer index 4
        for j in range(h4.size(0)):
            n = int(b["attention_mask"][j].sum())
            states.append(h4[j, :n].half()); masks.append(n)
    return states, masks

for variant in ["with_ellie", "participant_only"]:
    os.makedirs(f"cache/{variant}", exist_ok=True)
    for split, lab in [("train", labels_trdev(f"{D}/train_split_Depression_AVEC2017.csv")),
                       ("dev", labels_trdev(f"{D}/dev_split_Depression_AVEC2017.csv")),
                       ("test", labels_test())]:
        path = f"cache/{variant}/{split}.pt"
        if os.path.exists(path): print("cached", path); continue
        data = []
        for pid, (items, total) in lab.items():
            t = turns(pid, variant)
            st, ln = layer4_states(t)
            data.append({"id": pid, "states": st, "lens": ln, "items": items, "total": total, "n_turns": len(t)})
        torch.save(data, path)
        print(variant, split, len(data), "interviews; mean turns",
              round(sum(d["n_turns"] for d in data) / len(data), 1), flush=True)
