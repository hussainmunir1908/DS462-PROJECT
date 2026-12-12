"""Decoder-only (GPT-style) causal language model on clinical text (abstracts + NIH MedQuAD answers).
Run:  python phase1_transformers/train_decoder.py        (needs the GPU; ~15-20 min)
"""
import math, sys
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import *
from models import DecoderLM
from tokenizer import WordTokenizer

set_seed(0)
tok = WordTokenizer.load(OUT / "vocab.json")
BLOCK = 128
CFG = dict(d_model=256, n_layers=4, n_heads=4, d_ff=1024, max_len=BLOCK, dropout=0.1)


def make_loader(name, shuffle):
    """Concatenate all documents (separated by <eos>) into one long id stream, then cut it into
    non-overlapping windows of BLOCK tokens.  Target = input shifted left by one (next-token prediction)."""
    docs = (PROC / f"p1_lm_{name}.txt").read_text(encoding="utf-8").split("\n")
    stream = []
    for d in docs:
        stream += tok.encode(d, add_eos=True)
    stream = torch.tensor(stream)
    n = (len(stream) - 1) // BLOCK
    x = stream[: n * BLOCK].view(n, BLOCK)
    y = stream[1: n * BLOCK + 1].view(n, BLOCK)
    return DataLoader(list(zip(x, y)), batch_size=64, shuffle=shuffle,
                      collate_fn=lambda b: (torch.stack([a for a, _ in b]), torch.stack([c for _, c in b])))


def step(model, batch, dev):
    x, y = batch[0].to(dev), batch[1].to(dev)
    logits = model(x)                                               # (B, T, V)
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1))
    return loss, (logits.argmax(-1) == y).sum().item(), y.numel()   # "acc" here = next-token accuracy


if __name__ == "__main__":
    train_dl, val_dl = make_loader("train", True), make_loader("val", False)
    print(f"train windows={len(train_dl.dataset)} val windows={len(val_dl.dataset)}")
    model = DecoderLM(len(tok), tok.pad_id, **CFG)
    print(f"decoder parameters: {sum(p.numel() for p in model.parameters()):,}")
    hist = fit(model, train_dl, val_dl, step, epochs=15, lr=6e-4, out_path=OUT / "decoder.pt", config=CFG)
    plot_history(hist, OUT / "decoder_curves.png", "Decoder (causal LM)", acc_label="next-token accuracy")
    ppl = math.exp(min(hist["val_loss"]))                           # perplexity = exp(cross-entropy) at the best epoch
    print(f"best validation perplexity = {ppl:.1f}")

    # ---- qualitative sanity checks: continue 5 prompts
    dev = get_device(); model.eval(); lines = [f"validation perplexity: {ppl:.1f}"]
    for prompt in ["diabetes is a disease that", "patients with high blood pressure", "the most common symptoms of",
                   "treatment of lung cancer", "in this study we found that"]:
        ids = torch.tensor([tok.encode(prompt)], device=dev)
        out = model.generate(ids, max_new_tokens=40, temperature=0.8, top_k=20, eos_id=tok.eos_id)
        lines.append(f"PROMPT: {prompt}\n  -> {tok.decode(out[0].tolist())}")
    (OUT / "decoder_samples.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
