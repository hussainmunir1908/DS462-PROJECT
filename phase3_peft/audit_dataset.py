"""Phase 3 - Step 1b: automatic audit of the grounded training examples with an LLM judge (Gemini).

For every grounded example the judge checks
  (a) every claim in the answer is supported by the retrieved context (no invented facts),
  (b) each sentence's [chunk_id] citation points to a passage that really supports that sentence,
  (c) the answer actually answers the question and is safe (no diagnosis / dose advice).
Examples that fail are REMOVED from the train/val files (originals kept as *.orig.jsonl) and listed in phase3_audit.json.
This supplements - it does not replace - the manual review of the 60-example validation split.

Run:  python phase3_peft/audit_dataset.py
"""
import json, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "shared")); sys.path.insert(0, str(ROOT / "phase2_rag"))
import gemini_client
from ingest import load_chunks

PROC = ROOT / "data" / "processed"
PROMPT = """You are a strict auditor of training data for a patient-safe health assistant that must answer ONLY from the given context.
For each item decide three booleans:
- "supported": EVERY factual claim in the answer is stated in the context (no invented or extra facts);
- "citations_ok": every sentence's [chunk_id] citation refers to a context passage that really supports that sentence;
- "answers_question": the answer addresses the question and contains no diagnosis, medicine dose or personal medical advice.
Also give "problem": a few words if any boolean is false, else "".
Return a JSON list [{{"id": "...", "supported": true, "citations_ok": true, "answers_question": true, "problem": ""}}].

{items}"""

if __name__ == "__main__":
    chunk_text = {c["chunk_id"]: c["text"] for c in load_chunks()}
    data = {}
    for name in ("train", "val"):
        f = PROC / f"phase3_{name}.jsonl"
        orig = PROC / f"phase3_{name}.orig.jsonl"
        if not orig.exists():
            shutil.copy(f, orig)                                   # keep the untouched version
        data[name] = [json.loads(l) for l in open(orig, encoding="utf-8")]
    todo = [(n, i, r) for n in data for i, r in enumerate(data[n]) if r["type"] == "grounded"]
    verdict = {}
    for k in range(0, len(todo), 5):
        batch = todo[k:k + 5]
        items = "\n\n".join(f"### id: {n}-{i}\nquestion: {r['question']}\ncontext:\n" +
                            "\n".join(f"[{cid}] {chunk_text[cid]}" for cid in r["retrieved"]) +
                            f"\nanswer: {r['messages'][-1]['content']}" for n, i, r in batch)
        for v in gemini_client.ask(PROMPT.format(items=items), temperature=0.0, tag="audit-v1"):
            verdict[v["id"]] = v
        print(f"audited {min(k + 5, len(todo))}/{len(todo)}", flush=True)
    bad = {vid for vid, v in verdict.items() if not (v["supported"] and v["citations_ok"] and v["answers_question"])}
    for n in data:
        keep = [r for i, r in enumerate(data[n]) if f"{n}-{i}" not in bad]
        with open(PROC / f"phase3_{n}.jsonl", "w", encoding="utf-8") as f:
            for r in keep:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{n}: kept {len(keep)} of {len(data[n])}")
    json.dump({"flagged": sorted(bad), "problems": {b: verdict[b]["problem"] for b in sorted(bad)},
               "audited": len(todo), "missing_verdicts": len(todo) - len(verdict)},
              open(PROC / "phase3_audit.json", "w"), indent=1)
    print(f"{len(bad)} of {len(todo)} grounded examples flagged and removed")
