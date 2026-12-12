"""Tiny word-level tokenizer written from scratch.

Special tokens: <pad>=0, <unk>=1, <bos>=2, <eos>=3, <cls>=4.
Text is lower-cased and split into words / numbers / single punctuation marks with a regex.
Words seen fewer than `min_freq` times in the training data map to <unk>.
"""
import json
import re
from collections import Counter

PAD, UNK, BOS, EOS, CLS = "<pad>", "<unk>", "<bos>", "<eos>", "<cls>"
SPECIALS = [PAD, UNK, BOS, EOS, CLS]
_TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+(?:\.\d+)?|[^\sa-z\d]")


def split_words(text: str):
    return _TOKEN_RE.findall(text.lower())


class WordTokenizer:
    def __init__(self, itos=None):
        self.itos = itos or list(SPECIALS)
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    # ---- building the vocabulary
    @classmethod
    def build(cls, texts, max_vocab=8000, min_freq=2):
        counts = Counter(w for t in texts for w in split_words(t))
        itos = list(SPECIALS)
        for w, c in counts.most_common(max_vocab - len(SPECIALS)):
            if c >= min_freq:
                itos.append(w)
        return cls(itos)

    # ---- ids
    @property
    def pad_id(self): return self.stoi[PAD]
    @property
    def bos_id(self): return self.stoi[BOS]
    @property
    def eos_id(self): return self.stoi[EOS]
    @property
    def cls_id(self): return self.stoi[CLS]
    @property
    def unk_id(self): return self.stoi[UNK]
    def __len__(self): return len(self.itos)

    def encode(self, text: str, max_len=None, add_cls=False, add_bos=False, add_eos=False):
        ids = [self.stoi.get(w, self.unk_id) for w in split_words(text)]
        pre = ([self.cls_id] if add_cls else []) + ([self.bos_id] if add_bos else [])
        post = [self.eos_id] if add_eos else []
        if max_len is not None:                               # truncate the middle part, keep specials
            ids = ids[: max(0, max_len - len(pre) - len(post))]
        return pre + ids + post

    def decode(self, ids, skip_special=True):
        words = [self.itos[i] for i in ids if not (skip_special and self.itos[i] in SPECIALS)]
        text = " ".join(words)
        return re.sub(r"\s+([.,;:!?%)])", r"\1", text).replace("( ", "(")

    # ---- save / load
    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.itos, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))
