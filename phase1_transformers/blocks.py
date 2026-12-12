"""
Transformer building blocks written from scratch (no nn.Transformer / nn.MultiheadAttention).

Notation used in every shape comment:
    B = batch size, T = target/decoder length, S = source/encoder length,
    D = d_model, H = number of heads, Dh = D // H (per-head size), V = vocab size.

Mask convention (IMPORTANT, used everywhere):
    mask is a BOOL tensor, True = "this key position may be attended to",
    False = "blocked". Blocked scores are set to -1e9 before softmax so they get ~0 weight.
    (We use -1e9 instead of -inf so a fully padded row can never produce NaN.)

References (cited as required by the handout):
    * Vaswani et al., "Attention Is All You Need" (2017)
    * Harvard NLP, "The Annotated Transformer"
    * Karpathy, minGPT
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- masks
def make_pad_mask(ids: torch.Tensor, pad_id: int) -> torch.Tensor:
    """ids: (B, L) token ids  ->  (B, 1, 1, L) bool, True where token is NOT padding.
    The two singleton dims broadcast over heads and over query positions."""
    return (ids != pad_id).unsqueeze(1).unsqueeze(2)


def make_causal_mask(length: int, device) -> torch.Tensor:
    """Look-ahead mask  ->  (1, 1, L, L) bool lower-triangular matrix.
    Row i (query position i) may attend only to columns j <= i (no peeking at the future)."""
    return torch.tril(torch.ones(length, length, dtype=torch.bool, device=device)).unsqueeze(0).unsqueeze(0)


# --------------------------------------------------------------------------- positional encoding
class PositionalEncoding(nn.Module):
    """Fixed sinusoidal positions:  PE[pos, 2i] = sin(pos / 10000^(2i/D)),  PE[pos, 2i+1] = cos(...)."""

    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)                                   # (max_len, D)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)       # (max_len, 1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))  # (D/2,)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))                          # (1, max_len, D), not trained

    def forward(self, x):                                                    # x: (B, L, D)
        return x + self.pe[:, : x.size(1)]


class TokenEmbedding(nn.Module):
    """Token embedding scaled by sqrt(D) (as in the original paper) + positional encoding + dropout."""

    def __init__(self, vocab_size: int, d_model: int, max_len: int, dropout: float, pad_id: int):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        # std = D^-0.5 so that (embedding * sqrt(D)) has unit variance. PyTorch's default (std = 1) makes the tied
        # output layer produce huge logits at the start (initial loss ~40 instead of ~ln(V) = 9).
        nn.init.normal_(self.emb.weight, mean=0.0, std=d_model ** -0.5)
        with torch.no_grad():
            self.emb.weight[pad_id].zero_()
        self.pos = PositionalEncoding(d_model, max_len)
        self.drop = nn.Dropout(dropout)
        self.scale = math.sqrt(d_model)

    def forward(self, ids):                                                  # ids: (B, L) -> (B, L, D)
        return self.drop(self.pos(self.emb(ids) * self.scale))


# --------------------------------------------------------------------------- attention
def scaled_dot_product_attention(q, k, v, mask=None, dropout=None):
    """Attention(Q,K,V) = softmax(Q K^T / sqrt(Dh)) V
    q: (B, H, Tq, Dh)   k, v: (B, H, Tk, Dh)   mask: broadcastable to (B, H, Tq, Tk), True = keep
    returns (output (B, H, Tq, Dh), attention weights (B, H, Tq, Tk))."""
    dh = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(dh)                         # (B, H, Tq, Tk)
    if mask is not None:
        scores = scores.masked_fill(~mask, -1e9)                             # blocked positions -> ~0 after softmax
    weights = F.softmax(scores, dim=-1)                                      # normalise over keys
    if dropout is not None:
        weights = dropout(weights)
    return weights @ v, weights                                              # (B, H, Tq, Dh)


class MultiHeadAttention(nn.Module):
    """Project to Q,K,V, split into H heads, attend in parallel, concatenate, project back.
    Works for self-attention (query == key == value source) and cross-attention
    (query from decoder, key/value from encoder output)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.h, self.dh = n_heads, d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.last_weights = None                                             # kept for visualisation / debugging

    def _split(self, x):                                                     # (B, L, D) -> (B, H, L, Dh)
        B, L, _ = x.shape
        return x.view(B, L, self.h, self.dh).transpose(1, 2)

    def forward(self, query, key, value, mask=None):
        # query: (B, Tq, D);  key/value: (B, Tk, D)
        q, k, v = self._split(self.w_q(query)), self._split(self.w_k(key)), self._split(self.w_v(value))
        out, self.last_weights = scaled_dot_product_attention(q, k, v, mask, self.drop)   # (B, H, Tq, Dh)
        B, _, Tq, _ = out.shape
        out = out.transpose(1, 2).contiguous().view(B, Tq, self.h * self.dh)              # concat heads -> (B, Tq, D)
        return self.w_o(out)


class FeedForward(nn.Module):
    """Position-wise FFN: Linear(D -> 4D) -> GELU -> Linear(4D -> D), applied to every position independently."""

    def __init__(self, d_model: int, d_ff: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))

    def forward(self, x):                                                    # (B, L, D) -> (B, L, D)
        return self.net(x)


# --------------------------------------------------------------------------- layers
# We use "pre-LayerNorm" residual blocks:  x = x + Sublayer(LayerNorm(x)).
# (Same residual + LayerNorm ingredients as the paper, but trains more stably for small models.)
class EncoderLayer(nn.Module):
    """Bidirectional self-attention (only padding is masked) + FFN."""

    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad_mask):                                          # x: (B, S, D), pad_mask: (B,1,1,S)
        h = self.ln1(x)
        x = x + self.drop(self.attn(h, h, h, pad_mask))                      # residual 1
        x = x + self.drop(self.ffn(self.ln2(x)))                             # residual 2
        return x


class DecoderLayer(nn.Module):
    """Masked (causal) self-attention + optional cross-attention to encoder output + FFN.
    With enc_out=None it is a GPT-style block (no cross-attention is used)."""

    def __init__(self, d_model, n_heads, d_ff, dropout, cross_attention: bool):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout) if cross_attention else None
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.ln1, self.ln2, self.ln3 = nn.LayerNorm(d_model), nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, self_mask, enc_out=None, cross_mask=None):
        # x: (B, T, D); self_mask: (B,1,T,T) = causal AND padding; enc_out: (B, S, D); cross_mask: (B,1,1,S)
        h = self.ln1(x)
        x = x + self.drop(self.self_attn(h, h, h, self_mask))
        if self.cross_attn is not None:
            h = self.ln2(x)
            x = x + self.drop(self.cross_attn(h, enc_out, enc_out, cross_mask))   # Q from decoder, K/V from encoder
        x = x + self.drop(self.ffn(self.ln3(x)))
        return x
