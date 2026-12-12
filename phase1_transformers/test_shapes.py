"""Sanity tests for the from-scratch Transformers (forward passes only, NO training).
Run:  python phase1_transformers/test_shapes.py
Checks tensor shapes and, more importantly, that the masks really work:
  1. causal mask  : changing a FUTURE token must not change earlier logits (decoder)
  2. padding mask : adding <pad> tokens must not change the output (encoder, decoder)
  3. cross-attn   : decoder output depends on the source sentence (enc-dec)
"""
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import EncoderClassifier, DecoderLM, Seq2Seq
from blocks import make_causal_mask, make_pad_mask

torch.manual_seed(0)
V, PAD = 100, 0
B, S, T = 3, 12, 9

print("causal mask for length 5 (True = allowed):")
print(make_causal_mask(5, "cpu")[0, 0].int())

# ---- encoder
enc = EncoderClassifier(V, n_classes=5, pad_id=PAD).eval()
x = torch.randint(5, V, (B, S))
logits = enc(x)
print("encoder logits", tuple(logits.shape)); assert logits.shape == (B, 5)
x_pad = torch.cat([x, torch.zeros(B, 6, dtype=torch.long)], dim=1)       # append padding
assert torch.allclose(enc(x), enc(x_pad), atol=1e-5), "padding changed encoder output!"
print("encoder: padding invariance OK")

# ---- decoder-only
dec = DecoderLM(V, PAD).eval()
y = torch.randint(5, V, (B, T))
out = dec(y)
print("decoder logits", tuple(out.shape)); assert out.shape == (B, T, V)
y2 = y.clone(); y2[:, -1] = (y2[:, -1] - 5 + 1) % (V - 5) + 5                       # change ONLY the last token
assert torch.allclose(dec(y)[:, :-1], dec(y2)[:, :-1], atol=1e-5), "future token leaked into the past!"
assert not torch.allclose(dec(y)[:, -1], dec(y2)[:, -1])
print("decoder: causal mask OK (no future leakage)")
y_pad = torch.cat([y, torch.zeros(B, 4, dtype=torch.long)], dim=1)
assert torch.allclose(dec(y)[:, :T], dec(y_pad)[:, :T], atol=1e-5), "right-padding changed decoder output!"
print("decoder: padding invariance OK")

# ---- encoder-decoder
s2s = Seq2Seq(V, PAD).eval()
src, tgt = torch.randint(5, V, (B, S)), torch.randint(5, V, (B, T))
o = s2s(src, tgt)
print("seq2seq logits", tuple(o.shape)); assert o.shape == (B, T, V)
src2 = src.clone(); src2[:, 0] = (src2[:, 0] - 5 + 1) % (V - 5) + 5
assert not torch.allclose(s2s(src, tgt), s2s(src2, tgt)), "decoder ignores the encoder!"
tgt2 = tgt.clone(); tgt2[:, -1] = (tgt2[:, -1] - 5 + 1) % (V - 5) + 5
assert torch.allclose(s2s(src, tgt)[:, :-1], s2s(src, tgt2)[:, :-1], atol=1e-5), "target future leak!"
src_pad = torch.cat([src, torch.zeros(B, 5, dtype=torch.long)], dim=1)
assert torch.allclose(s2s(src, tgt), s2s(src_pad, tgt), atol=1e-5), "source padding leaked via cross-attention!"
print("seq2seq: cross-attention + causal + source-padding masks OK")

for name, m in (("encoder", enc), ("decoder", dec), ("seq2seq", s2s)):
    print(f"{name:8s} parameters: {sum(p.numel() for p in m.parameters()):,}")
print("ALL SANITY CHECKS PASSED")
