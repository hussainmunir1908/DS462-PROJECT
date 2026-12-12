"""Draft candidate benchmark questions (answerable ones) from chunks of the held-out BENCHMARK documents.

Gemini proposes, for each selected chunk, a self-contained question, the exact evidence sentence and a short
reference answer.  Gold chunk ids = every chunk that contains the evidence sentence (the 40-word overlap means a
sentence can live in two neighbouring chunks).  A human (us) then reviews every candidate before it is used:
the result of the review is data/processed/benchmark.json (built by build_benchmark_final.py).

Run:  python phase2_rag/make_benchmark.py
"""
import json, random, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "phase2_rag")); sys.path.insert(0, str(ROOT / "shared"))
from ingest import load_chunks, PROC
import gemini_client

PROMPT = """You are helping build an evaluation set for a health Q&A assistant that answers from public WHO / NIH documents.
For EACH passage below write ONE question that a patient or student could ask, such that:
- the question can be answered completely and ONLY from that passage;
- it is self-contained: name the disease/topic explicitly (never say "the passage", "this document", "it");
- it asks about a specific fact (cause, symptom, prevention, treatment, number, recommendation, definition, risk group);
- it does NOT ask for personal diagnosis, doses or prescriptions.
Also return "evidence": ONE sentence copied EXACTLY (character for character) from the passage that contains the answer,
and "reference": the correct answer in 1-2 sentences using only facts from the passage.
Return a JSON list: [{{"chunk_id": "...", "question": "...", "evidence": "...", "reference": "..."}}, ...]

PASSAGES:
{passages}
"""


def norm(s):
    return re.sub(r"\W+", " ", s.lower()).strip()


def main():
    chunks = load_chunks()
    split = json.load(open(PROC / "doc_split.json"))
    rng = random.Random(7)
    picked = []
    by_doc = {}
    for c in chunks:
        if c["doc_id"] in split["eval_docs"] and 70 <= c["n_words"] <= 230:
            by_doc.setdefault(c["doc_id"], []).append(c)
    for d in sorted(by_doc):                                   # one chunk per eval document ...
        picked.append(rng.choice(by_doc[d]))
    extra_pool = [c for d in by_doc for c in by_doc[d] if c not in picked]
    picked += rng.sample(extra_pool, 9)                        # ... plus 9 extra chunks from random eval docs
    rng.shuffle(picked)
    cands = []
    for i in range(0, len(picked), 6):
        batch = picked[i:i + 6]
        text = "\n\n".join(f"### chunk_id: {c['chunk_id']}\n{c['text']}" for c in batch)
        reply = gemini_client.ask(PROMPT.format(passages=text), tag="benchmark-v1")
        for item in reply:
            cid = item["chunk_id"]
            src = next((c for c in batch if c["chunk_id"] == cid), None)
            if not src:
                continue
            ev = norm(item["evidence"])
            gold = [c["chunk_id"] for c in chunks if c["doc_id"] == src["doc_id"] and ev and ev in norm(c["text"])]
            cands.append({"source_chunk": cid, "doc": src["doc_id"], "section": src["section"], "question": item["question"],
                          "evidence": item["evidence"], "reference": item["reference"], "gold_chunks": gold,
                          "evidence_found": bool(gold)})
        print(f"batch {i // 6 + 1}: {len(cands)} candidates so far", flush=True)
    json.dump(cands, open(PROC / "benchmark_candidates.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(len(cands), "candidates;", sum(c["evidence_found"] for c in cands), "with verified evidence sentence")


if __name__ == "__main__":
    main()
