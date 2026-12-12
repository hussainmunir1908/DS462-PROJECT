"""Phase 2 - Step 2: indexing and retrieval.

  * Dense retrieval : BAAI/bge-small-en-v1.5 embeddings (normalised) stored in a FAISS inner-product index
                      -> inner product == cosine similarity (range about 0..1 for related text)
  * Sparse retrieval: BM25 over the same text (good at exact terms like drug names / numbers)
  * Hybrid          : Reciprocal Rank Fusion (RRF):  score(d) = sum over rankers of 1 / (60 + rank_of_d)
Every result carries the DENSE cosine score, which is what the "Insufficient evidence" threshold uses
(RRF scores are rank-based and cannot say whether a hit is actually relevant).
"""
import re, sys
from pathlib import Path
import numpy as np
import faiss
from rank_bm25 import BM25Okapi

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ingest import load_chunks, PROC

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "     # recommended by the bge authors
STOP = set("a an the of and or to in on for with is are was were be been it this that what which who how do does "
           "can i my me you your should if at by as from about".split())


def tokenize(t):
    return [w for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in STOP]


def chunk_text_for_index(c):
    """Text that is embedded / BM25-indexed: title and section give each chunk its context."""
    return f"{c['title']} - {c['section']}. {c['text']}"


class Retriever:
    def __init__(self, chunks_file=None, device="cpu"):
        from sentence_transformers import SentenceTransformer
        self.chunks_file = Path(chunks_file) if chunks_file else PROC / "chunks.jsonl"
        self.chunks = load_chunks(self.chunks_file)
        self.id2idx = {c["chunk_id"]: i for i, c in enumerate(self.chunks)}
        self.model = SentenceTransformer(EMBED_MODEL, device=device)
        cache = self.chunks_file.with_suffix(".emb.npy")
        if cache.exists() and np.load(cache).shape[0] == len(self.chunks):
            self.emb = np.load(cache)
        else:
            self.emb = self.model.encode([chunk_text_for_index(c) for c in self.chunks], batch_size=32,
                                         normalize_embeddings=True, show_progress_bar=False).astype("float32")
            np.save(cache, self.emb)
        self.index = faiss.IndexFlatIP(self.emb.shape[1])
        self.index.add(self.emb)
        self.bm25 = BM25Okapi([tokenize(chunk_text_for_index(c)) for c in self.chunks])

    def _dense(self, query, n):
        q = self.model.encode([QUERY_PREFIX + query], normalize_embeddings=True).astype("float32")
        scores, idx = self.index.search(q, n)
        return list(zip(idx[0].tolist(), scores[0].tolist())), q[0]

    def _bm25(self, query, n):
        s = self.bm25.get_scores(tokenize(query))
        idx = np.argsort(-s)[:n]
        return [(int(i), float(s[i])) for i in idx]

    def search(self, query, k=4, mode="hybrid", pool=20):
        """Return top-k results: dicts with the chunk, its dense cosine score and the ranking score."""
        dense, qvec = self._dense(query, pool)
        if mode == "dense":
            ranked = [(i, s) for i, s in dense[:k]]
        elif mode == "bm25":
            ranked = self._bm25(query, k)
        else:                                                             # hybrid = RRF of dense and BM25 rankings
            fused = {}
            for ranking in (dense, self._bm25(query, pool)):
                for rank, (i, _) in enumerate(ranking):
                    fused[i] = fused.get(i, 0.0) + 1.0 / (60 + rank + 1)
            ranked = sorted(fused.items(), key=lambda x: -x[1])[:k]
        out = []
        for i, score in ranked:
            out.append({**self.chunks[i], "dense_score": float(self.emb[i] @ qvec), "rank_score": float(score)})
        return out


if __name__ == "__main__":
    r = Retriever()
    print(f"indexed {len(r.chunks)} chunks, embedding dim {r.emb.shape[1]}")
    for q in ["What are the symptoms of diabetes?", "How can I prevent malaria?", "Who is the president of France?"]:
        print("\nQ:", q)
        for h in r.search(q, k=3, mode="hybrid"):
            print(f"  dense={h['dense_score']:.3f} {h['chunk_id']:32s} [{h['section'][:30]}] {h['text'][:70]}...")
