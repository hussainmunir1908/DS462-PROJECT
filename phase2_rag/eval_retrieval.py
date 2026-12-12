"""Phase 2 evaluation of RETRIEVAL (CPU only):
  1. Recall@k and MRR on the 30 answerable benchmark questions, for
       - search mode  : dense | bm25 | hybrid (RRF)
       - top-k        : 1, 3, 4, 5, 8
       - chunk size   : 100/20, 200/40 (default), 300/60  (words / overlap words)
     Gold = chunks that contain the human-verified evidence sentence (recomputed for every chunking).
  2. The similarity threshold for the "Insufficient evidence" fallback, chosen on the DEV set only, then
     checked on the benchmark (answerable questions kept vs out-of-scope questions blocked).
Run:  python phase2_rag/eval_retrieval.py
"""
import json, re, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "phase2_rag"))
from ingest import build_chunks, save, PROC
from retriever import Retriever

OUT = ROOT / "outputs" / "phase2"
OUT.mkdir(parents=True, exist_ok=True)
CONFIGS = [(100, 20), (200, 40), (300, 60)]
KS = [1, 3, 4, 5, 8]
MODES = ["dense", "bm25", "hybrid"]


def norm(s):
    return re.sub(r"\W+", " ", s.lower()).strip()


def gold_ids(chunks, q):
    ev = norm(q["evidence"])
    return {c["chunk_id"] for c in chunks if c["doc_id"] == q["doc"] and ev in norm(c["text"])}


def retrieval_metrics(ret, questions, mode, ks):
    recalls = {k: [] for k in ks}
    rr = []
    for q in questions:
        gold = gold_ids(ret.chunks, q)
        ranked = [h["chunk_id"] for h in ret.search(q["question"], k=10, mode=mode)]
        for k in ks:
            recalls[k].append(float(bool(gold & set(ranked[:k]))))
        pos = next((i + 1 for i, cid in enumerate(ranked) if cid in gold), None)
        rr.append(1.0 / pos if pos else 0.0)
    return {f"recall@{k}": float(np.mean(v)) for k, v in recalls.items()} | {"mrr@10": float(np.mean(rr))}


def best_score(ret, question, mode="hybrid", k=4):
    return max(h["dense_score"] for h in ret.search(question, k=k, mode=mode))


if __name__ == "__main__":
    bench = json.load(open(PROC / "benchmark.json", encoding="utf-8"))
    answerable = [q for q in bench if q["type"] == "answerable"]
    results = {}
    default_ret = None
    for cw, ow in CONFIGS:
        f = PROC / ("chunks.jsonl" if (cw, ow) == (200, 40) else f"chunks_{cw}_{ow}.jsonl")
        if not f.exists():
            save(build_chunks(cw, ow), f)
        ret = Retriever(f)
        if (cw, ow) == (200, 40):
            default_ret = ret
        print(f"\n=== chunking {cw}/{ow}: {len(ret.chunks)} chunks ===")
        for mode in MODES:
            m = retrieval_metrics(ret, answerable, mode, KS)
            results[f"{cw}/{ow}|{mode}"] = m | {"n_chunks": len(ret.chunks)}
            print(f"{mode:7s} " + "  ".join(f"R@{k}={m[f'recall@{k}']:.2f}" for k in KS) + f"  MRR@10={m['mrr@10']:.3f}")

    # ---------------- threshold selection on the DEV set
    dev = json.load(open(PROC / "dev_questions.json", encoding="utf-8"))
    ans_scores = np.array([best_score(default_ret, d["question"]) for d in dev if d["type"] == "answerable"])
    oos_scores = np.array([best_score(default_ret, d["question"]) for d in dev if d["type"] == "out_of_scope"])
    best_t, best_j = None, -1
    for t in np.arange(0.40, 0.90, 0.01):
        j = min((ans_scores >= t).mean(), (oos_scores < t).mean())        # worst of: answerable kept, out-of-scope blocked
        if j > best_j + 1e-9:
            best_t, best_j = float(round(t, 2)), float(j)
    print(f"\nDEV scores  answerable: min={ans_scores.min():.3f} mean={ans_scores.mean():.3f} | "
          f"out-of-scope: max={oos_scores.max():.3f} mean={oos_scores.mean():.3f}")
    # choose the middle of the plateau of equally good thresholds (more robust than its edge)
    good = [float(round(t, 2)) for t in np.arange(0.40, 0.90, 0.01)
            if min((ans_scores >= t).mean(), (oos_scores < t).mean()) >= best_j - 1e-9]
    threshold = float(round(float(np.mean([min(good), max(good)])), 2))
    print(f"threshold plateau on dev: {min(good)}..{max(good)} (worst-class rate {best_j:.2f}) -> chosen threshold = {threshold}")

    b_ans = np.array([best_score(default_ret, q["question"]) for q in answerable])
    b_oos = np.array([best_score(default_ret, q["question"]) for q in bench if q["type"].startswith("out_of_scope")])
    kept, blocked = (b_ans >= threshold).mean(), (b_oos < threshold).mean()
    print(f"BENCHMARK with threshold {threshold}: answerable kept {kept:.2%} | out-of-scope blocked {blocked:.2%}")
    for q in bench:
        if q["type"].startswith("out_of_scope"):
            print(f"   {best_score(default_ret, q['question']):.3f} {q['type']:22s} {q['question']}")
    results["threshold"] = {"chosen": threshold, "dev_answerable_min": float(ans_scores.min()), "dev_oos_max": float(oos_scores.max()),
                            "benchmark_answerable_kept": float(kept), "benchmark_oos_blocked": float(blocked)}
    json.dump(results, open(OUT / "retrieval_results.json", "w"), indent=1)

    # ---------------- figures
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for mode in MODES:
        ax[0].plot(KS, [results[f"200/40|{mode}"][f"recall@{k}"] for k in KS], "o-", label=mode)
    ax[0].set(title="Recall@k by retrieval mode (chunk 200/40)", xlabel="k", ylabel="Recall@k", ylim=(0, 1.02)); ax[0].legend(); ax[0].grid(alpha=.3)
    for cw, ow in CONFIGS:
        ax[1].plot(KS, [results[f"{cw}/{ow}|hybrid"][f"recall@{k}"] for k in KS], "o-", label=f"{cw} words / {ow} overlap")
    ax[1].set(title="Recall@k by chunk size (hybrid)", xlabel="k", ylabel="Recall@k", ylim=(0, 1.02)); ax[1].legend(); ax[1].grid(alpha=.3)
    bins = np.linspace(0.3, 1.0, 29)
    ax[2].hist(ans_scores, bins, alpha=.7, label="answerable (dev)"); ax[2].hist(oos_scores, bins, alpha=.7, label="out-of-scope (dev)")
    ax[2].axvline(threshold, color="k", ls="--", label=f"threshold {threshold}")
    ax[2].set(title="Best dense similarity per question", xlabel="cosine similarity", ylabel="questions"); ax[2].legend()
    fig.tight_layout(); fig.savefig(OUT / "retrieval_results.png", dpi=150)
    print("saved", OUT / "retrieval_results.png")
