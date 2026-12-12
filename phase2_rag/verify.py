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
