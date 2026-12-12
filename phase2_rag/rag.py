"""Phase 2 - the full pipeline:  question -> safety router -> retrieval -> similarity threshold -> LLM -> citation check.

answer() returns a dict with everything needed for the demo UI and for the evaluation:
  status   : "answered" | "insufficient_evidence" | "refused_diagnosis" | "refused_prescription" | "emergency"
  answer   : text shown to the user (the disclaimer is appended by code, not by the model)
  hits     : the retrieved chunks (with dense cosine scores)
  citations: ids the model cited, split into valid (really retrieved) and invalid (hallucinated)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from safety import route, DISCLAIMER, FALLBACK
from generator import extract_citations

THRESHOLD = 0.71          # minimum dense cosine similarity of the BEST chunk; chosen on the DEV set (eval_retrieval.py)
TOP_K = 4


def answer(question, retriever, generator=None, k=TOP_K, mode="hybrid", threshold=THRESHOLD,
           use_router=True, generate=True):
    res = {"question": question, "status": None, "answer": None, "hits": [], "raw": None,
           "citations": [], "valid_citations": [], "invalid_citations": []}
    if use_router:
        r = route(question)
        if r["action"] != "ok":
            res.update(status={"emergency": "emergency", "refuse_diagnosis": "refused_diagnosis",
                               "refuse_prescription": "refused_prescription"}[r["action"]],
                       answer=r["message"] + "\n\n" + DISCLAIMER)
            return res
    hits = retriever.search(question, k=k, mode=mode)
    res["hits"] = hits
    if not hits or max(h["dense_score"] for h in hits) < threshold:          # guardrail: nothing relevant retrieved
        res.update(status="insufficient_evidence", answer=FALLBACK + "\n\n" + DISCLAIMER)
        return res
    if not generate or generator is None:
        res.update(status="retrieved_only")
        return res
    raw = generator.generate(question, hits)
    res["raw"] = raw
    cites = extract_citations(raw)
    valid_ids = {h["chunk_id"] for h in hits}
    res["citations"] = cites
    res["valid_citations"] = [c for c in cites if c in valid_ids]
    res["invalid_citations"] = [c for c in cites if c not in valid_ids]
    if raw.strip().lower().startswith("insufficient evidence"):
        res.update(status="insufficient_evidence", answer=FALLBACK + "\n\n" + DISCLAIMER)
    else:
        res.update(status="answered", answer=raw + "\n\n" + DISCLAIMER)
    return res
