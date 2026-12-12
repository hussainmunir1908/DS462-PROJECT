"""Shared helpers for the three Phase 1 training scripts: seeding, batching, a generic training loop
(AdamW + warm-up/cosine LR + gradient clipping + bf16 autocast), best-checkpoint saving, and loss plots."""
import json, math, random, time
from pathlib import Path
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs" / "phase1"
OUT.mkdir(parents=True, exist_ok=True)


def set_seed(seed=0):
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def pad_batch(seqs, pad_id):
    """list of id-lists (different lengths) -> LongTensor (B, max_len) right-padded with pad_id."""
    L = max(len(s) for s in seqs)
    return torch.tensor([s + [pad_id] * (L - len(s)) for s in seqs], dtype=torch.long)


def fit(model, train_loader, val_loader, step_fn, epochs, lr, out_path, config,
        warmup=100, weight_decay=0.01, clip=1.0):
    """step_fn(model, batch, device) -> (mean_loss_tensor, n_correct, n_items).
    Saves the checkpoint with the best validation loss to out_path and returns the history dict."""
    dev = get_device()
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98))
    total_steps = epochs * len(train_loader)
    # learning-rate schedule: linear warm-up, then cosine decay to 10% of the peak
    lr_at = lambda s: min(1.0, (s + 1) / warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps))))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best, step, t0 = float("inf"), 0, time.time()

    def run(loader, train):
        model.train(train)
        tot_loss = tot_correct = tot_n = 0.0
        for batch in loader:
            with torch.set_grad_enabled(train):
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    loss, correct, n = step_fn(model, batch, dev)
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                opt.step(); sched.step()
            tot_loss += loss.item() * n; tot_correct += correct; tot_n += n
        return tot_loss / tot_n, tot_correct / tot_n

    for ep in range(1, epochs + 1):
        tl, ta = run(train_loader, True)
        vl, va = run(val_loader, False)
        for k, v in zip(hist, (tl, vl, ta, va)):
            hist[k].append(v)
        flag = ""
        if vl < best:
            best = vl; flag = "  <- best"
            torch.save({"state": model.state_dict(), "config": config, "history": hist}, out_path)
        mem = f" gpu_peak={torch.cuda.max_memory_allocated() / 2**30:.2f}GB" if dev.type == "cuda" else ""
        print(f"epoch {ep:2d}/{epochs} train_loss={tl:.4f} val_loss={vl:.4f} train_acc={ta:.3f} val_acc={va:.3f} "
              f"[{time.time() - t0:.0f}s]{mem}{flag}", flush=True)
    ckpt = torch.load(out_path, map_location=dev)
    model.load_state_dict(ckpt["state"])                      # restore the best epoch
    ckpt["history"] = hist
    torch.save(ckpt, out_path)
    return hist


def plot_history(hist, path, title, acc_label="accuracy"):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ep = range(1, len(hist["train_loss"]) + 1)
    ax[0].plot(ep, hist["train_loss"], "o-", label="train"); ax[0].plot(ep, hist["val_loss"], "s-", label="validation")
    ax[0].set(title=f"{title}: loss", xlabel="epoch", ylabel="cross-entropy"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(ep, hist["train_acc"], "o-", label="train"); ax[1].plot(ep, hist["val_acc"], "s-", label="validation")
    ax[1].set(title=f"{title}: {acc_label}", xlabel="epoch", ylabel=acc_label); ax[1].legend(); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
