"""Bonus: automated claim-level citation verification.

For every sentence of an answer we take the passage(s) it cites (as short sentence windows) and ask an NLI model (cross-encoder/nli-deberta-v3-base):
  "does the cited passage ENTAIL this sentence?"   premise = passage, hypothesis = sentence (citation tags removed)
A sentence is `supported` if the best entailment probability over its cited passages >= 0.5.
Sentences with no citation, or citing an id that was not retrieved, are flagged as `unverified`.
"""
import re
from functools import lru_cache

CITE = re.compile(r"\[([A-Za-z0-9_\-]+_Chunk\d+)\]")
NLI_MODEL = "cross-encoder/nli-deberta-v3-base"          # output order: contradiction, entailment, neutral


@lru_cache(maxsize=1)
def _nli():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(NLI_MODEL, device="cpu")


RELATED_SIM, RELATED_CONTRA = 0.84, 0.3        # bge-small cosine and max contradiction probability (chosen on 108 test sentences)


@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")


def _similarity(claim, windows):
    e = _embedder().encode([claim] + windows, normalize_embeddings=True)
    return float((e[1:] @ e[0]).max())


def _windows(passage, size=2):
    """All windows of 1..size consecutive sentences of a passage."""
    sents = [x for x in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", passage.strip()) if x]
    return [" ".join(sents[i:i + n]) for n in range(1, size + 1) for i in range(0, max(1, len(sents) - n + 1))]


def _split(text):
    return [s for s in re.split(r"(?<=[.!?\]])\s+(?=[A-Z\[])", text.strip()) if len(s.split()) >= 3]


def verify_answer(answer, chunk_text, threshold=0.5):
    """chunk_text: dict chunk_id -> text of the RETRIEVED chunks.  Returns a list of per-sentence verdicts."""
    import numpy as np
    out = []
    for s in _split(answer):
        ids = CITE.findall(s)
        claim = re.sub(r"\s+", " ", CITE.sub("", s)).strip()
        valid = [i for i in ids if i in chunk_text]
        if not ids:
            out.append({"sentence": claim, "cited": [], "status": "unverified (no citation)", "entailment": 0.0}); continue
        if not valid:
            out.append({"sentence": claim, "cited": ids, "status": "unverified (cited id not retrieved)", "entailment": 0.0}); continue
        # NLI models are trained on short premises and fail on 150-word passages, so compare the claim with short
        # windows (1-2 consecutive sentences) of every cited passage and keep the best entailment probability.
        pairs = [(w, claim) for i in valid for w in _windows(chunk_text[i])]
        probs = np.asarray(_nli().predict(pairs, apply_softmax=True, batch_size=32))
        p = float(probs[:, 1].max())
        if p >= threshold:
            status = "supported"
        elif _similarity(claim, [w for i in valid for w in _windows(chunk_text[i], 3)]) >= RELATED_SIM and probs[:, 0].max() < RELATED_CONTRA:
            # NLI did not confirm it, but the wording is very close to the cited text and nothing contradicts it
            # (typical for paraphrases of lists). NOT counted as supported: a hallucination can score high here too.
            status = "related to cited passage (check source)"
        else:
            status = "NOT supported by cited passage"
        out.append({"sentence": claim, "cited": ids, "entailment": p, "status": status})
    return out


if __name__ == "__main__":
    ctx = {"WHO_malaria_Chunk1": "Malaria is caused by Plasmodium parasites spread to people through the bites of infected female Anopheles mosquitoes. "
                                 "Symptoms include fever, chills and headache."}
    ans = ("Malaria is spread by the bites of infected female Anopheles mosquitoes [WHO_malaria_Chunk1]. "
           "Common symptoms are fever, chills and headache [WHO_malaria_Chunk1]. "
           "It can be cured with a single aspirin tablet [WHO_malaria_Chunk1]. "
           "Bed nets are the best prevention.")
    for v in verify_answer(ans, ctx):
        print(f"{v['status']:38s} p={v['entailment']:.2f} | {v['sentence']}")


# ---------------------------------------------------------------------------------------------------------------------------
# LLM-judge verification (Gemini). Much better than NLI on paraphrases and bulleted lists; the local NLI model above is the
# offline fallback. Only the model's answer sentences and the cited PUBLIC WHO/MedlinePlus passages are sent to the API.
# ---------------------------------------------------------------------------------------------------------------------------
JUDGE_PROMPT = """You are a strict fact-checker for a health Q&A system. For each numbered CLAIM below you are given the SOURCE passages it cites.
Decide using ONLY those source passages (never outside knowledge):
- "supported": every fact in the claim is stated in the sources or follows directly from them (paraphrases, synonyms and list summaries are fine).
- "partial": part of the claim is supported but some detail (a number, a name, a drug, an extra statement) is not in the sources.
- "unsupported": the claim is not in the sources, is about something else, or contradicts them.
Numbers, negations and named entities must match exactly.
Judge each claim ONLY against the SOURCES printed directly under it. A claim can be true in the real world and still be "unsupported"
because its sources do not say it.
For "supported" and "partial" you MUST copy, word for word, the shortest span of the sources that backs the claim into "quote".
If you cannot copy such a span, the verdict is "unsupported".
Reply with JSON only: a list of {{"id": <number>, "verdict": "supported"|"partial"|"unsupported", "quote": "<verbatim span or empty>", "reason": "<=15 words"}}.

{items}"""
JUDGE_STATUS = {"supported": "supported", "partial": "partially supported (check source)", "unsupported": "NOT supported by cited passage"}


def _judge_call(claims, chunk_text):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shared"))
    import gemini_client
    blocks = [f"### CLAIM {k}: {c}\nSOURCES:\n" + "\n".join(f"[{i}] {chunk_text[i]}" for i in ids) for k, (c, ids) in enumerate(claims)]
    def parse(out, claim_list):
        res = {}
        for o in out:
            k = int(o["id"])
            verdict, reason, quote = o.get("verdict", "unsupported"), o.get("reason", ""), o.get("quote", "") or ""
            if verdict in ("supported", "partial") and 0 <= k < len(claim_list):
                if not _quote_in_sources(quote, [chunk_text[i] for i in claim_list[k][1]]):   # the judge must prove it with a real quote
                    verdict, reason = "unsupported", "no matching quote found in the cited passages"
            res[k] = (verdict, reason)
        return res

    res = parse(gemini_client.ask(JUDGE_PROMPT.format(items="\n\n".join(blocks)), temperature=0.0, tag="claim_judge_v2"), claims)
    # second look: batch judging is noisy, so every sentence that was not marked supported is judged again on its own
    for k, (verdict, _) in list(res.items()):
        if verdict != "supported" and 0 <= k < len(claims):
            c, ids = claims[k]
            one = [(c, ids)]
            blk = [f"### CLAIM 0: {c}\nSOURCES:\n" + "\n".join(f"[{i}] {chunk_text[i]}" for i in ids)]
            second = parse(gemini_client.ask(JUDGE_PROMPT.format(items="\n\n".join(blk)), temperature=0.0, tag="claim_judge_v2_single"), one)
            if 0 in second and second[0][0] == "supported":
                res[k] = second[0]
    return res


def _norm(t):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9% ]+", " ", t.lower())).strip()


def _quote_in_sources(quote, passages, min_overlap=0.85):
    """True if the judge's quote really occurs in one of the cited passages (exact, or >=85% of its word 3-grams)."""
    q = _norm(quote)
    if len(q.split()) < 3:
        return False
    for p in passages:
        p = _norm(p)
        if q in p:
            return True
        qt, pt = q.split(), p.split()
        qg = {tuple(qt[i:i + 3]) for i in range(len(qt) - 2)}
        pg = {tuple(pt[i:i + 3]) for i in range(len(pt) - 2)}
        if qg and len(qg & pg) / len(qg) >= min_overlap:
            return True
    return False


def verify_answer_judge(answer, chunk_text, timeout=60):
    """Same output format as verify_answer (plus 'reason' and 'judge'), but verdicts come from a Gemini judge.
    Falls back to the local NLI verifier if the API key is missing, the quota is gone or the call takes longer than `timeout` s."""
    import concurrent.futures
    todo, out = [], []
    for s in _split(answer):
        ids = CITE.findall(s)
        claim = re.sub(r"\s+", " ", CITE.sub("", s)).strip()
        valid = [i for i in ids if i in chunk_text]
        if not ids:
            out.append({"sentence": claim, "cited": [], "status": "unverified (no citation)", "entailment": 0.0, "reason": "no citation", "judge": "rule"})
        elif not valid:
            out.append({"sentence": claim, "cited": ids, "status": "unverified (cited id not retrieved)", "entailment": 0.0, "reason": "cited id not retrieved", "judge": "rule"})
        else:
            out.append(None); todo.append((len(out) - 1, claim, ids, valid))
    if not todo:
        return out
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        res = ex.submit(_judge_call, [(c, v) for _, c, _, v in todo], chunk_text).result(timeout=timeout)
        if len(res) < len(todo):
            raise RuntimeError("judge returned too few verdicts")
        for k, (pos, claim, ids, _) in enumerate(todo):
            verdict, reason = res[k]
            out[pos] = {"sentence": claim, "cited": ids, "status": JUDGE_STATUS.get(verdict, JUDGE_STATUS["unsupported"]),
                        "entailment": {"supported": 1.0, "partial": 0.5}.get(verdict, 0.0), "reason": reason, "judge": "gemini"}
    except Exception:                                   # no key / quota / timeout / bad reply -> local NLI
        nli = {v["sentence"]: v for v in verify_answer(answer, chunk_text)}
        for pos, claim, ids, _ in todo:
            v = nli[claim]
            out[pos] = {**v, "reason": f"local NLI score {v['entailment']:.2f}", "judge": "nli"}
    finally:
        ex.shutdown(wait=False)
    return out
