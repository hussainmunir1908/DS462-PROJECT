"""Encoder-Decoder (T5/BART-style) model: abstract body -> one-line headline (title).
Run:  python phase1_transformers/train_seq2seq.py        (needs the GPU; ~15-20 min)
"""
import json, sys
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *
from models import Seq2Seq
from tokenizer import WordTokenizer

set_seed(0)
tok = WordTokenizer.load(OUT / "vocab.json")
SRC_LEN, TGT_LEN = 200, 30
CFG = dict(d_model=256, n_layers=3, n_heads=4, d_ff=1024, max_src_len=SRC_LEN, max_tgt_len=TGT_LEN + 8, dropout=0.1)


def make_loader(name, shuffle):
    rows = read_jsonl(PROC / f"p1_s2s_{name}.jsonl")
    data = []
    for r in rows:
        src = tok.encode(r["src"], max_len=SRC_LEN)
        t = tok.encode(r["tgt"], max_len=TGT_LEN)
        data.append((src, [tok.bos_id] + t, t + [tok.eos_id]))     # decoder input / expected output (shifted by one)
    collate = lambda b: tuple(pad_batch([x[i] for x in b], tok.pad_id) for i in range(3))
    return DataLoader(data, batch_size=64, shuffle=shuffle, collate_fn=collate), rows


def step(model, batch, dev):
    src, tgt_in, tgt_out = (t.to(dev) for t in batch)
    logits = model(src, tgt_in)                                     # (B, T, V)
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), tgt_out.reshape(-1), ignore_index=tok.pad_id)
    keep = tgt_out != tok.pad_id
    return loss, ((logits.argmax(-1) == tgt_out) & keep).sum().item(), keep.sum().item()


def summarise(model, srcs, dev):
    """Greedy-decode headlines for a list of source id-lists; cut each output at the first <eos>."""
    outs = []
    for i in range(0, len(srcs), 64):
        src = pad_batch(srcs[i:i + 64], tok.pad_id).to(dev)
        ys = model.generate(src, tok.bos_id, tok.eos_id, max_len=TGT_LEN).tolist()
        for y in ys:
            y = y[1:]
            outs.append(tok.decode(y[: y.index(tok.eos_id)] if tok.eos_id in y else y))
    return outs


if __name__ == "__main__":
    train_dl, _ = make_loader("train", True)
    val_dl, _ = make_loader("val", False)
    model = Seq2Seq(len(tok), tok.pad_id, **CFG)
    print(f"seq2seq parameters: {sum(p.numel() for p in model.parameters()):,}")
    hist = fit(model, train_dl, val_dl, step, epochs=20, lr=5e-4, out_path=OUT / "seq2seq.pt", config=CFG)
    plot_history(hist, OUT / "seq2seq_curves.png", "Encoder-Decoder (headline generation)", acc_label="token accuracy")

    # ---- test: ROUGE + qualitative samples
    from rouge_score import rouge_scorer
    dev = get_device(); model.eval()
    test_rows = read_jsonl(PROC / "p1_s2s_test.jsonl")
    preds = summarise(model, [tok.encode(r["src"], max_len=SRC_LEN) for r in test_rows], dev)
    sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"])
    ref_norm = lambda s: tok.decode(tok.encode(s, max_len=TGT_LEN))   # same normalisation (lower-case, tokenised) for refs
    res = {k: 0.0 for k in ("rouge1", "rouge2", "rougeL")}
    for p, r in zip(preds, test_rows):
        s = sc.score(ref_norm(r["tgt"]), p)
        for k in res: res[k] += s[k].fmeasure / len(preds)
    print("TEST ROUGE:", {k: round(v, 4) for k, v in res.items()})
    json.dump(res, open(OUT / "seq2seq_results.json", "w"), indent=1)
    lines = [f"TEST ROUGE: {res}"]
    for i in range(6):
        lines.append(f"[{i}] SOURCE: {test_rows[i]['src'][:200]}...\n    REFERENCE: {test_rows[i]['tgt']}\n    MODEL:     {preds[i]}")
    (OUT / "seq2seq_samples.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
