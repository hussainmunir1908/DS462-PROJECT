"""Phase 1 data preparation (no training here).

Creates, under data/processed/:
  p1_cls_{train,val,test}.jsonl   {"text", "label"}   encoder task: 5-way topic classification of abstracts
  p1_lm_{train,val}.txt           one document per line  decoder task: next-token LM on clinical text
  p1_s2s_{train,val,test}.jsonl   {"src", "tgt"}      enc-dec task: abstract body -> one-line headline
and outputs/phase1/vocab.json (word-level vocabulary built from TRAIN splits only, to avoid leakage).

Data: TimSchopf/medical_abstracts (CC BY-SA 3.0)  +  lavita/MedQuAD (NIH answers).
Run:  python phase1_transformers/data_prep.py
"""
import json, random, re, sys
from pathlib import Path
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tokenizer import WordTokenizer

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "phase1"
PROC.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
rng = random.Random(0)

LABELS = ["neoplasms", "digestive system diseases", "nervous system diseases",
          "cardiovascular diseases", "general pathological conditions"]   # dataset ids 1..5 -> 0..4


def dump_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def squash(t):
    return re.sub(r"\s+", " ", t).strip()


# ---------------------------------------------------------------- encoder (classification)
ds = load_dataset("TimSchopf/medical_abstracts")
train_all = [{"text": squash(x["medical_abstract"]), "label": x["condition_label"] - 1} for x in ds["train"]]
test = [{"text": squash(x["medical_abstract"]), "label": x["condition_label"] - 1} for x in ds["test"]]
rng.shuffle(train_all)
n_val = int(0.1 * len(train_all))
cls_val, cls_train = train_all[:n_val], train_all[n_val:]
dump_jsonl(PROC / "p1_cls_train.jsonl", cls_train)
dump_jsonl(PROC / "p1_cls_val.jsonl", cls_val)
dump_jsonl(PROC / "p1_cls_test.jsonl", test)
print(f"classification: train={len(cls_train)} val={len(cls_val)} test={len(test)}")

# ---------------------------------------------------------------- enc-dec (abstract -> headline)
# Each abstract starts with its own title sentence; we use title as the 1-line "summary" target.
TITLE_RE = re.compile(r"^(.{15,200}?[a-z0-9\)])\.\s+([A-Z].*)$", re.S)
pairs = []
for r in train_all + test:
    m = TITLE_RE.match(r["text"])
    if not m:
        continue
    title, body = m.group(1).strip(), m.group(2).strip()
    if 4 <= len(title.split()) <= 25 and len(body.split()) >= 40:
        pairs.append({"src": body, "tgt": title})
rng.shuffle(pairs)
n_t = int(0.05 * len(pairs))
s2s_test, s2s_val, s2s_train = pairs[:n_t], pairs[n_t:2 * n_t], pairs[2 * n_t:]
dump_jsonl(PROC / "p1_s2s_train.jsonl", s2s_train)
dump_jsonl(PROC / "p1_s2s_val.jsonl", s2s_val)
dump_jsonl(PROC / "p1_s2s_test.jsonl", s2s_test)
print(f"enc-dec: train={len(s2s_train)} val={len(s2s_val)} test={len(s2s_test)}  e.g. {pairs[0]['tgt']!r}")

# ---------------------------------------------------------------- decoder (language model text)
mq = load_dataset("lavita/MedQuAD")["train"]
answers = list({squash(a) for a in mq["answer"] if a and len(a) > 200})
rng.shuffle(answers)
answers = answers[:6000]
lm_train = [r["text"] for r in cls_train] + answers[:5700]
lm_val = [r["text"] for r in cls_val] + answers[5700:]
rng.shuffle(lm_train)
for name, docs in (("train", lm_train), ("val", lm_val)):
    (PROC / f"p1_lm_{name}.txt").write_text("\n".join(docs), encoding="utf-8")
print(f"language model: train docs={len(lm_train)} val docs={len(lm_val)}")

# ---------------------------------------------------------------- vocabulary (train splits only)
texts = [r["text"] for r in cls_train] + answers[:5700] + [p["tgt"] for p in s2s_train]
tok = WordTokenizer.build(texts, max_vocab=8000, min_freq=2)
tok.save(OUT / "vocab.json")
json.dump(LABELS, open(OUT / "labels.json", "w"))
print(f"vocab size = {len(tok)}")
