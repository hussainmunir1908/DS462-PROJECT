"""Encoder-only (BERT-style) classifier: medical abstract -> 5 topic classes.
Run:  python phase1_transformers/train_encoder.py        (needs the GPU; ~10 min)
"""
import json, sys
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *
from models import EncoderClassifier
from tokenizer import WordTokenizer

set_seed(0)
tok = WordTokenizer.load(OUT / "vocab.json")
LABELS = json.load(open(OUT / "labels.json"))
MAX_LEN = 256
CFG = dict(d_model=256, n_layers=3, n_heads=4, d_ff=1024, max_len=MAX_LEN, dropout=0.1)


def make_loader(name, shuffle):
    rows = read_jsonl(PROC / f"p1_cls_{name}.jsonl")
    data = [(tok.encode(r["text"], max_len=MAX_LEN, add_cls=True), r["label"]) for r in rows]
    collate = lambda b: (pad_batch([x for x, _ in b], tok.pad_id), torch.tensor([y for _, y in b]))
    return DataLoader(data, batch_size=64, shuffle=shuffle, collate_fn=collate), rows


def step(model, batch, dev):
    ids, labels = batch[0].to(dev), batch[1].to(dev)
    logits = model(ids)                                             # (B, 5)
    loss = F.cross_entropy(logits, labels)
    return loss, (logits.argmax(-1) == labels).sum().item(), len(labels)


if __name__ == "__main__":
    train_dl, _ = make_loader("train", True)
    val_dl, _ = make_loader("val", False)
    test_dl, test_rows = make_loader("test", False)
    model = EncoderClassifier(len(tok), len(LABELS), tok.pad_id, **CFG)
    print(f"encoder parameters: {sum(p.numel() for p in model.parameters()):,}")
    hist = fit(model, train_dl, val_dl, step, epochs=10, lr=5e-4, out_path=OUT / "encoder.pt", config=CFG)
    plot_history(hist, OUT / "encoder_curves.png", "Encoder (topic classification)")

    # ---- test set evaluation + confusion matrix
    from sklearn.metrics import confusion_matrix, classification_report
    dev = get_device(); model.eval(); preds, probs, golds = [], [], []
    with torch.no_grad():
        for ids, y in test_dl:
            p = F.softmax(model(ids.to(dev)).float(), -1).cpu()
            preds += p.argmax(-1).tolist(); probs += p.max(-1).values.tolist(); golds += y.tolist()
    acc = sum(int(a == b) for a, b in zip(preds, golds)) / len(golds)
    print(f"TEST accuracy = {acc:.4f}")
    report = classification_report(golds, preds, target_names=LABELS, digits=3)
    print(report); print(confusion_matrix(golds, preds))
    json.dump({"test_accuracy": acc, "params": sum(p.numel() for p in model.parameters()), "config": CFG},
              open(OUT / "encoder_results.json", "w"), indent=1)

    # ---- qualitative sanity checks (first 6 test abstracts)
    lines = []
    for i in range(6):
        lines.append(f"[{i}] {test_rows[i]['text'][:160]}...\n    true: {LABELS[golds[i]]} | predicted: {LABELS[preds[i]]} "
                     f"(confidence {probs[i]:.2f}) {'OK' if preds[i] == golds[i] else 'WRONG'}")
    (OUT / "encoder_samples.txt").write_text("\n".join(lines) + "\n\n" + report, encoding="utf-8")
    print("\n".join(lines))
