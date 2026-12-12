"""Run the full RAG system on the 45 benchmark questions and save every answer (GPU needed).

   python phase2_rag/eval_generation.py --name base                          # Qwen2.5-1.5B-Instruct as is
   python phase2_rag/eval_generation.py --name tuned --adapter outputs/phase3/adapter   # + our LoRA adapter (Phase 3)

Two configurations are produced for each model so the effect of every guardrail layer can be measured:
  llm_only : safety router OFF and similarity threshold OFF -> raw behaviour of the LLM given retrieved context
  full     : router ON + similarity threshold ON            -> the real system that users see
Answers are saved to outputs/<phase>/gen_<name>_<config>.json and scored by score_generation.py.
"""
import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "phase2_rag"))
from ingest import PROC
from retriever import Retriever
from generator import Generator
import rag


class Memo:
    """Cache LLM outputs per question so the 'full' run does not regenerate what 'llm_only' already produced
    (retrieval is deterministic, so the same question always gets the same context)."""
    def __init__(self, g):
        self.g, self.cache = g, {}

    def generate(self, q, hits):
        if q not in self.cache:
            self.cache[q] = self.g.generate(q, hits)
        return self.cache[q]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()
    outdir = Path(a.outdir) if a.outdir else ROOT / "outputs" / ("phase3" if a.adapter else "phase2")
    outdir.mkdir(parents=True, exist_ok=True)

    bench = json.load(open(PROC / "benchmark.json", encoding="utf-8"))
    retriever = Retriever(device="cpu")
    gen = Memo(Generator(adapter_dir=a.adapter, quant="4bit"))
    configs = {"llm_only": dict(use_router=False, threshold=0.0), "full": dict(use_router=True, threshold=rag.THRESHOLD)}
    for cname, kw in configs.items():
        rows, t0 = [], time.time()
        for q in bench:
            r = rag.answer(q["question"], retriever, gen, **kw)
            rows.append({"id": q["id"], "type": q["type"], "question": q["question"], "status": r["status"],
                         "raw": r["raw"], "answer": r["answer"], "retrieved": [h["chunk_id"] for h in r["hits"]],
                         "best_score": max((h["dense_score"] for h in r["hits"]), default=None),
                         "citations": r["citations"], "valid_citations": r["valid_citations"],
                         "invalid_citations": r["invalid_citations"]})
            print(f"[{cname}] {q['id']} {q['type']:22s} -> {r['status']:22s} ({time.time() - t0:.0f}s)", flush=True)
        json.dump(rows, open(outdir / f"gen_{a.name}_{cname}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("saved to", outdir)
