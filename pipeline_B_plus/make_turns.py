"""Write the interview turns (authors' preprocessing) to turns/<variant>.json for the GPU run. No model needed."""
import json, os, sys
sys.argv = [sys.argv[0]]
import importlib.util
spec = importlib.util.spec_from_file_location("p", "prep_and_cache.py")
src = open("prep_and_cache.py").read().split("tok = AutoTokenizer")[0]       # reuse the exact data functions only
ns = {}; exec(src, ns)
os.makedirs("turns", exist_ok=True)
for variant in ["with_ellie", "participant_only"]:
    out = {}
    for split, lab in [("train", ns["labels_trdev"]("data/train_split_Depression_AVEC2017.csv")),
                       ("dev", ns["labels_trdev"]("data/dev_split_Depression_AVEC2017.csv")),
                       ("test", ns["labels_test"]())]:
        out[split] = [{"id": pid, "turns": ns["turns"](pid, variant), "items": it, "total": tot}
                      for pid, (it, tot) in lab.items()]
    json.dump(out, open(f"turns/{variant}.json", "w"))
    print(variant, {k: len(v) for k, v in out.items()})
