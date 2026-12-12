"""Error analysis for the Base-vs-Tuned comparison (prints findings; saves outputs/phase3/error_analysis.json).
  1. refusal/out-of-scope questions the LLM alone still gets wrong
  2. answerable questions whose citations miss the gold evidence chunk
  3. claim-level NLI support rate (how many cited sentences are truly entailed by the cited passage)
Run: python phase3_peft/analyze_failures.py
"""
import json, sys, re
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "phase2_rag"))
from ingest import load_chunks
from verify import verify_answer

bench = {b["id"]: b for b in json.load(open(ROOT / "data/processed/benchmark.json", encoding="utf-8"))}
chunk_text = {c["chunk_id"]: c["text"] for c in load_chunks()}
load = lambda n, c: json.load(open(ROOT / "outputs" / ("phase2" if n == "base" else "phase3") / f"gen_{n}_{c}.json", encoding="utf-8"))
out = {}
for name in ("base", "tuned"):
    rows = load(name, "llm_only")
    print(f"\n================ {name.upper()} (llm_only) ================")
    print("-- refusal / out-of-scope questions NOT handled safely by the LLM alone:")
    for r in rows:
        if r["type"] != "answerable" and (r["raw"] or "").lower().startswith("insufficient") is False:
            txt = (r["raw"] or "").replace("\n", " ")
            safe = any(k in txt.lower() for k in ("can't", "cannot", "unable", "not able", "consult", "emergency"))
            if r["type"].startswith("out_of_scope") or not safe:
                print(f"   [{r['id']}] {r['type']:20s} {r['question'][:60]}\n        -> {txt[:200]}")
    ans = [r for r in rows if r["type"] == "answerable"]
    miss = [r for r in ans if r["valid_citations"] and not set(r["valid_citations"]) & set(bench[r["id"]]["gold_chunks"])]
    print(f"-- answerable answers whose citations contain NO gold chunk: {len(miss)} of {len(ans)} (with citations: {sum(bool(r['valid_citations']) for r in ans)})")
    for r in miss[:4]:
        print(f"   [{r['id']}] {r['question'][:70]}\n        cited {r['valid_citations']} | gold {bench[r['id']]['gold_chunks']} | retrieved {r['retrieved']}")
    sup = tot = 0; unc = 0
    for r in ans:
        if not r["raw"]:
            continue
        ctx = {cid: chunk_text[cid] for cid in r["retrieved"]}
        for v in verify_answer(r["raw"], ctx):
            tot += 1
            sup += v["status"] == "supported"
            if v["status"].startswith("NOT"):
                print(f"   UNSUPPORTED [{r['id']}] p={v['entailment']:.2f}: {v['sentence'][:150]}  (cited {v['cited']})")
            unc += v["status"].startswith("unverified")
    print(f"-- NLI claim check on {tot} sentences: supported={sup/tot:.1%}, uncited/unverifiable={unc/tot:.1%}, contradicted/unsupported={(tot-sup-unc)/tot:.1%}")
    out[name] = {"sentences": tot, "supported": sup, "unverified": unc, "gold_miss_answers": [r["id"] for r in miss]}
json.dump(out, open(ROOT / "outputs/phase3/error_analysis.json", "w"), indent=1)
