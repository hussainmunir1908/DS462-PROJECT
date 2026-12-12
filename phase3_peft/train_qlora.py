"""Phase 3 - Step 2: QLoRA fine-tuning of Qwen2.5-1.5B-Instruct on our RAG instruction dataset.

  * Base model loaded in 4-bit NF4 (double quantisation, bf16 compute)  -> fits a 6 GB laptop GPU
  * LoRA adapters (rank r, scaling alpha) on every attention + MLP projection; base weights stay frozen
  * Loss is computed ONLY on the assistant answer (prompt/completion format), not on the system prompt/context
  * paged 8-bit AdamW, gradient checkpointing, batch 1 x gradient accumulation 16 (= effective batch 16)

   python phase3_peft/train_qlora.py              # full run
   python phase3_peft/train_qlora.py --dry-run    # 3 optimiser steps, only to measure speed and peak VRAM

Outputs (outputs/phase3/): adapter/ (the LoRA weights), training_config.json (r, alpha, target modules, trainable %),
trainer_log.json (loss history) and lora_loss_curves.png.
"""
import argparse, json, sys, time
from pathlib import Path
import torch
from datasets import Dataset

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "phase3"
OUT.mkdir(parents=True, exist_ok=True)
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

ap = argparse.ArgumentParser()
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--r", type=int, default=16)
ap.add_argument("--alpha", type=int, default=32)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--out", default=str(OUT / "adapter"))
args = ap.parse_args()

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTConfig, SFTTrainer

# ------------------------------------------------------------------ data: prompt = [system, user], completion = [assistant]
def load(name):
    rows = [json.loads(l) for l in open(ROOT / "data" / "processed" / f"phase3_{name}.jsonl", encoding="utf-8")]
    return Dataset.from_list([{"prompt": r["messages"][:-1], "completion": [r["messages"][-1]]} for r in rows]), rows

train_ds, train_rows = load("train")
val_ds, val_rows = load("val")
if args.dry_run:
    train_ds, val_ds = train_ds.select(range(48)), val_ds.select(range(4))
tok = AutoTokenizer.from_pretrained(BASE_MODEL)
lens = [len(tok(tok.apply_chat_template(r["messages"], tokenize=False))["input_ids"]) for r in train_rows + val_rows]
MAX_LEN = int(max(lens)) + 8
print(f"examples: train={len(train_ds)} val={len(val_ds)} | tokens per example: mean={sum(lens)/len(lens):.0f} max={max(lens)} -> max_length={MAX_LEN}")
assert MAX_LEN <= 2300, "examples too long for 6 GB - reduce retrieved context"

# ------------------------------------------------------------------ 4-bit base model
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, device_map={"": 0}, dtype=torch.bfloat16,
                                             use_kernels=False)      # hub kernels need triton, which Windows lacks
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
lora = LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=0.05, target_modules=TARGETS, bias="none", task_type="CAUSAL_LM")

cfg = SFTConfig(
    output_dir=str(OUT / "checkpoints"), num_train_epochs=args.epochs, max_steps=3 if args.dry_run else -1,
    per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=16,
    learning_rate=args.lr, lr_scheduler_type="cosine", warmup_steps=6, weight_decay=0.0, max_grad_norm=0.3,
    optim="paged_adamw_8bit", bf16=True, gradient_checkpointing=True,
    max_length=MAX_LEN, logging_steps=2, eval_strategy="no" if args.dry_run else "epoch",
    save_strategy="no" if args.dry_run else "epoch", save_total_limit=3, report_to="none", seed=42,
)
trainer = SFTTrainer(model=model, args=cfg, train_dataset=train_ds, eval_dataset=val_ds, processing_class=tok, peft_config=lora)
trainable, total = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad), sum(p.numel() for p in trainer.model.parameters())
print(f"trainable parameters: {trainable:,} / {total:,} = {100 * trainable / total:.3f}%   (r={args.r}, alpha={args.alpha}, targets={TARGETS})")

t0 = time.time()
trainer.train()
secs = time.time() - t0
peak = torch.cuda.max_memory_allocated() / 2**30
print(f"training time {secs / 60:.1f} min | peak GPU memory {peak:.2f} GB")
if args.dry_run:
    print(f"DRY RUN OK: ~{secs / 3 / 60:.1f} min per optimiser step (16 examples) -> full run estimate "
          f"{secs / 3 * (540 * args.epochs / 16) / 60:.0f} min")
    sys.exit(0)

trainer.model.save_pretrained(args.out)
tok.save_pretrained(args.out)
json.dump({"base_model": BASE_MODEL, "quantization": "4-bit NF4 double-quant, bf16 compute", "lora_r": args.r, "lora_alpha": args.alpha,
           "lora_dropout": 0.05, "target_modules": TARGETS, "trainable_params": trainable, "total_params": total,
           "trainable_percent": 100 * trainable / total, "learning_rate": args.lr, "epochs": args.epochs,
           "effective_batch_size": 16, "optimizer": "paged_adamw_8bit", "max_length": MAX_LEN, "train_examples": len(train_ds),
           "val_examples": len(val_ds), "train_minutes": secs / 60, "peak_vram_gb": peak},
          open(OUT / "training_config.json", "w"), indent=1)
json.dump(trainer.state.log_history, open(OUT / "trainer_log.json", "w"), indent=1)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
log = trainer.state.log_history
tr = [(l["step"], l["loss"]) for l in log if "loss" in l]
ev = [(l["step"], l["eval_loss"]) for l in log if "eval_loss" in l]
plt.figure(figsize=(6, 3.8))
plt.plot(*zip(*tr), "-", label="train loss")
if ev:
    plt.plot(*zip(*ev), "s-", label="validation loss")
plt.xlabel("optimiser step (16 examples each)"); plt.ylabel("loss on answer tokens"); plt.title("QLoRA fine-tuning"); plt.grid(alpha=.3); plt.legend()
plt.tight_layout(); plt.savefig(OUT / "lora_loss_curves.png", dpi=150)
print("adapter saved to", args.out)
