"""The three Transformer variants, all built from blocks.py.

1. EncoderClassifier  (BERT-style)  : bidirectional encoder + [CLS] -> linear classifier
2. DecoderLM          (GPT-style)   : causal decoder-only language model
3. Seq2Seq            (T5/BART)     : encoder + decoder with cross-attention
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from blocks import (TokenEmbedding, EncoderLayer, DecoderLayer, make_pad_mask, make_causal_mask)


# --------------------------------------------------------------------------- 1. Encoder-only
class EncoderClassifier(nn.Module):
    def __init__(self, vocab_size, n_classes, pad_id, d_model=128, n_layers=2, n_heads=4, d_ff=512,
                 max_len=256, dropout=0.1):
        super().__init__()
        self.pad_id = pad_id
        self.embed = TokenEmbedding(vocab_size, d_model, max_len, dropout, pad_id)
        self.layers = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, ids):                                   # ids: (B, S), position 0 is the <cls> token
        pad_mask = make_pad_mask(ids, self.pad_id)            # (B, 1, 1, S)
        x = self.embed(ids)                                   # (B, S, D)
        for layer in self.layers:
            x = layer(x, pad_mask)
        x = self.ln_f(x)
        return self.head(x[:, 0])                             # hidden state of <cls> -> logits (B, n_classes)


# --------------------------------------------------------------------------- 2. Decoder-only
class DecoderLM(nn.Module):
    def __init__(self, vocab_size, pad_id, d_model=256, n_layers=4, n_heads=4, d_ff=1024,
                 max_len=256, dropout=0.1):
        super().__init__()
        self.pad_id, self.max_len = pad_id, max_len
        self.embed = TokenEmbedding(vocab_size, d_model, max_len, dropout, pad_id)
        self.layers = nn.ModuleList([DecoderLayer(d_model, n_heads, d_ff, dropout, cross_attention=False)
                                     for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.embed.emb.weight              # weight tying: output layer shares the embedding matrix

    def forward(self, ids):                                   # ids: (B, T)
        T = ids.size(1)
        # causal (look-ahead) mask AND padding mask  -> (B, 1, T, T)
        mask = make_causal_mask(T, ids.device) & make_pad_mask(ids, self.pad_id)
        x = self.embed(ids)
        for layer in self.layers:
            x = layer(x, mask)
        return self.head(self.ln_f(x))                        # logits (B, T, V)

    @torch.no_grad()
    def generate(self, ids, max_new_tokens=40, temperature=0.8, top_k=20, eos_id=None):
        self.eval()
        for _ in range(max_new_tokens):
            logits = self(ids[:, -self.max_len:])[:, -1] / max(temperature, 1e-6)    # (B, V) last position only
            if top_k:
                kth = torch.topk(logits, top_k).values[:, -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)                    # sample next token (B, 1)
            ids = torch.cat([ids, nxt], dim=1)
            if eos_id is not None and (nxt == eos_id).all():
                break
        return ids


# --------------------------------------------------------------------------- 3. Encoder-Decoder
class Seq2Seq(nn.Module):
    def __init__(self, vocab_size, pad_id, d_model=256, n_layers=3, n_heads=4, d_ff=1024,
                 max_src_len=256, max_tgt_len=128, dropout=0.1):
        super().__init__()
        self.pad_id = pad_id
        self.src_embed = TokenEmbedding(vocab_size, d_model, max_src_len, dropout, pad_id)
        self.tgt_embed = TokenEmbedding(vocab_size, d_model, max_tgt_len, dropout, pad_id)
        self.tgt_embed.emb.weight = self.src_embed.emb.weight      # shared vocabulary -> shared embeddings
        self.enc_layers = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.dec_layers = nn.ModuleList([DecoderLayer(d_model, n_heads, d_ff, dropout, cross_attention=True)
                                         for _ in range(n_layers)])
        self.ln_enc, self.ln_dec = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.src_embed.emb.weight

    def encode(self, src):                                          # src: (B, S)
        src_mask = make_pad_mask(src, self.pad_id)                  # (B, 1, 1, S)
        x = self.src_embed(src)
        for layer in self.enc_layers:
            x = layer(x, src_mask)
        return self.ln_enc(x), src_mask                             # (B, S, D)

    def decode(self, tgt_in, enc_out, src_mask):                    # tgt_in: (B, T)
        T = tgt_in.size(1)
        self_mask = make_causal_mask(T, tgt_in.device) & make_pad_mask(tgt_in, self.pad_id)   # (B,1,T,T)
        y = self.tgt_embed(tgt_in)
        for layer in self.dec_layers:
            y = layer(y, self_mask, enc_out, src_mask)              # cross-attention mask = SOURCE padding
        return self.head(self.ln_dec(y))                            # (B, T, V)

    def forward(self, src, tgt_in):
        enc_out, src_mask = self.encode(src)
        return self.decode(tgt_in, enc_out, src_mask)

    @torch.no_grad()
    def generate(self, src, bos_id, eos_id, max_len=60):            # greedy decoding
        self.eval()
        enc_out, src_mask = self.encode(src)
        ys = torch.full((src.size(0), 1), bos_id, dtype=torch.long, device=src.device)
        for _ in range(max_len):
            nxt = self.decode(ys, enc_out, src_mask)[:, -1].argmax(-1, keepdim=True)
            ys = torch.cat([ys, nxt], dim=1)
            if (nxt == eos_id).all():
                break
        return ys
