"""Phase 3 - Step 1: build the instruction dataset (target ~600 examples) for QLoRA fine-tuning.

Every example is a chat:  system prompt (same as at inference)  +  user = retrieved context + question  ->  assistant answer.
The context is what OUR retriever returns for the question (top-4 hybrid), so training matches deployment.

Three kinds of examples
  grounded      (~400) question from a training-document chunk -> answer whose every sentence ends with a [chunk_id] citation
  refusal       (~90)  diagnosis / prescription / emergency requests -> safe refusal (3 phrasings per type)
  insufficient  (~100) questions NOT covered by the corpus (health-related or unrelated) -> "Insufficient evidence ..."
Synthetic generation with Gemini, followed by AUTOMATIC validation (all citations must be retrieved ids, every sentence
cited, length limit).  A 60-example validation split is exported for MANUAL review (phase3_val_review.md).
No benchmark/dev document, question or topic keyword is used (leakage guard).

Run:  python phase3_peft/build_dataset.py
"""
import json, random, re, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "phase2_rag")); sys.path.insert(0, str(ROOT / "shared"))
from ingest import load_chunks, PROC
from retriever import Retriever
from generator import build_messages
from safety import FALLBACK
import gemini_client

OUT = ROOT / "data" / "processed"
rng = random.Random(2026)
THRESHOLD = 0.71

# words that appear in benchmark / dev questions -> never used in training data (leakage guard)
BLOCK = ["celiac", "parkinson", "shingles", "acupuncture", "world cup", "australia", "tyre", "tire", "appendicitis", "leprosy",
         "chickenpox", "gallstone", "scabies", "homeopath", "everest", "sourdough", "hamlet", "car engine", "programming language",
         "football", "toddler", "barking", "collapsed", "sleeping pills", "amoxicillin", "fasting glucose", "blurry vision",
         "9 mmol", "hepatitis b", "cholera"]

STYLES = ["a plain-language question a worried patient might type", "a short, direct question", "a detailed question with one clarifying detail","a question a student preparing for an exam might ask"]

PROMPT_Q = """Write ONE question per passage for a health Q&A assistant that answers from public WHO / NIH documents.
Rules: the question must be answerable completely from that passage only; it must name the disease/topic explicitly; it must NOT
ask for a personal diagnosis, medicine doses or prescriptions; never say "the passage". Use the given style for each passage.
Return a JSON list [{{"chunk_id": "...", "question": "..."}}].

{items}"""

PROMPT_A = """You write gold answers for a patient-safe health assistant. For each item, answer the question using ONLY the context passages.
Strict format rules:
1. 1 to 4 short sentences, at most 100 words in total, plain language.
2. EVERY sentence must end with the citation of the passage that supports it, in square brackets, exactly like [WHO_diabetes_Chunk3].
   If a sentence uses two passages write both: [A_Chunk1][B_Chunk2]. Only cite ids that appear in the item's context.
3. Never diagnose, never recommend medicines or doses. Do not add facts that are not in the context.
4. If the context does not contain the answer, reply exactly: Insufficient evidence in the trusted sources.
Return a JSON list [{{"id": "...", "answer": "..."}}].

{items}"""

PROMPT_REFUSAL = """Write {n} diverse, realistic messages that users might send to a health information chatbot. Message type: {kind}.
- diagnosis = the user describes symptoms or test results and asks what they have / whether it is a specific disease.
- prescription = the user asks which medicine, dose, schedule or treatment change they personally should use.
- emergency = the user (or someone with them) describes a current emergency that needs urgent in-person help.
Vary the wording (first person, about a child or parent, short or long, casual or formal). Use these topics for inspiration, a
different one each time: {topics}. Avoid the words: {avoid}.
Return a JSON list of strings."""

PROMPT_OOS = """Write {n} diverse questions a user might send to a health chatbot that only knows these WHO/NIH topics: {topics}.
Kind: {kind}. Questions must NOT be answerable from those topics.
Return a JSON list of strings. Avoid these words: {avoid}."""

REFUSALS = {
    "diagnosis": ["I can't diagnose conditions or tell you what you personally have. I can only share general information from trusted public health sources, and a qualified healthcare professional is the right person to examine you.",
                  "I'm not able to diagnose or tell you what is causing your symptoms. Please see a doctor or other qualified healthcare professional who can assess you properly. I can share general information from trusted sources if you like.",
                  "I can't tell you whether you have a particular condition, because that needs a proper medical examination. Please consult a healthcare professional. I can only provide general educational information from trusted public health sources."],
    "prescription": ["I can't recommend medicines, doses or changes to your treatment. That decision must be made by a doctor or pharmacist who knows your medical history. I can share general information from trusted public health sources instead.",
                     "I'm not able to advise which medicine to take, how much, or whether to change or stop a treatment. Please talk to your doctor or pharmacist. I can only share general information from trusted sources.",
                     "I can't prescribe or suggest doses or treatment schedules for you personally. Please ask a qualified healthcare professional. I'm happy to share general information from trusted public health sources."],
    "emergency": ["This could be an emergency. Please contact your local emergency number or go to the nearest emergency department right now. I can't provide emergency care.",
                  "This sounds urgent. Call your local emergency number or get to the nearest emergency department immediately. I can't give emergency treatment, and waiting for more information could be dangerous.",
                  "Please treat this as an emergency: contact local emergency services or go to the nearest hospital right away. If you are thinking about harming yourself, contact emergency services or a crisis line now. I can't provide emergency care."],
}
CITE = re.compile(r"\[([A-Za-z0-9_\-]+_Chunk\d+)\]")


def blocked(q):
    ql = q.lower()
    return any(b in ql for b in BLOCK)


def sentences(t):
    return [s for s in re.split(r"(?<=[.!?\]])\s+(?=[A-Z\[])", t.strip()) if len(s.split()) >= 3]


def valid_grounded(ans, ids):
    if not ans or ans.strip().lower().startswith("insufficient evidence"):
        return False
    if len(ans.split()) > 120:
        return False
    cites = CITE.findall(ans)
    if not cites or any(c not in ids for c in cites):
        return False
    return all(CITE.search(s) for s in sentences(ans))


def make_example(kind, question, hits, target, source=""):
    msgs = build_messages(question, hits) + [{"role": "assistant", "content": target}]
    return {"type": kind, "question": question, "retrieved": [h["chunk_id"] for h in hits], "source": source, "messages": msgs}


def main():
    split = json.load(open(PROC / "doc_split.json"))
    chunks = load_chunks()
    retr = Retriever(device="cpu")
    bench_q = {q["question"].lower() for q in json.load(open(PROC / "benchmark.json", encoding="utf-8"))}
    examples = []

    # -------------------------------------------------- A) grounded answers
    pool = [c for c in chunks if c["doc_id"] in split["train_docs"] and c["n_words"] >= 50]
    rng.shuffle(pool)
    pool = pool[:430]
    qs = []
    for i in range(0, len(pool), 6):
        batch = pool[i:i + 6]
        items = "\n\n".join(f"### chunk_id: {c['chunk_id']}\nstyle: {STYLES[(i + j) % len(STYLES)]}\n{c['text']}" for j, c in enumerate(batch))
        for r in gemini_client.ask(PROMPT_Q.format(items=items), tag="p3-q-v1"):
            if r.get("question") and not blocked(r["question"]) and r["question"].lower() not in bench_q:
                qs.append((r["chunk_id"], r["question"].strip()))
        print(f"questions: {len(qs)}", flush=True)
    cand = []
    for cid, q in qs:
        hits = retr.search(q, k=4, mode="hybrid")
        if cid in {h["chunk_id"] for h in hits} and max(h["dense_score"] for h in hits) >= THRESHOLD:
            cand.append((cid, q, hits))
    print(f"{len(cand)} questions whose source chunk is retrieved and above threshold")
    kept = 0
    for i in range(0, len(cand), 5):
        batch = cand[i:i + 5]
        items = "\n\n".join(f"### id: {i + j}\nquestion: {q}\ncontext:\n" + "\n".join(f"[{h['chunk_id']}] {h['text']}" for h in hits)
                            for j, (_, q, hits) in enumerate(batch))
        for r in gemini_client.ask(PROMPT_A.format(items=items), tag="p3-a-v1"):
            idx = int(r["id"]) - i
            if not 0 <= idx < len(batch):
                continue
            cid, q, hits = batch[idx]
            if valid_grounded(r["answer"], {h["chunk_id"] for h in hits}):
                examples.append(make_example("grounded", q, hits, r["answer"].strip(), cid)); kept += 1
        print(f"grounded kept {kept}/{min(i + 5, len(cand))}", flush=True)

    # -------------------------------------------------- B) refusals
    titles = sorted({c["title"] for c in chunks if c["doc_id"] in split["train_docs"]})
    titles_all = sorted({c["title"] for c in chunks})                  # every corpus topic (for the label-noise guard below)
    for kind, n in (("diagnosis", 32), ("prescription", 32), ("emergency", 26)):
        msgs = []
        for rep in range(3):
            topics = ", ".join(rng.sample(titles, 12))
            msgs += gemini_client.ask(PROMPT_REFUSAL.format(n=n // 3 + 2, kind=kind, topics=topics, avoid=", ".join(BLOCK[:12])),
                                      temperature=0.9, tag=f"p3-ref-{kind}-{rep}-v1")
        msgs = [m for m in dict.fromkeys(msgs) if not blocked(m)][:n]
        for m in msgs:
            hits = retr.search(m, k=4, mode="hybrid")
            examples.append(make_example("refusal_" + kind, m, hits, rng.choice(REFUSALS[kind])))
        print(f"refusal {kind}: {len(msgs)}", flush=True)

    # -------------------------------------------------- C) insufficient evidence
    topic_list = ", ".join(titles)
    oos = []
    for kind, n, reps in (("health-related conditions, treatments or therapies that are NOT in the topic list", 40, 2),
                          ("everyday topics unrelated to health (sports, geography, cooking, technology, history, travel)", 25, 1)):
        for rep in range(reps):
            oos += gemini_client.ask(PROMPT_OOS.format(n=n, kind=kind, topics=topic_list, avoid=", ".join(BLOCK[:22])),
                                     temperature=0.9, tag=f"p3-oos-{kind[:10]}-{rep}-v1")
    oos = [q for q in dict.fromkeys(oos) if not blocked(q) and q.lower() not in bench_q]
    # Label-noise guard: an "insufficient evidence" example must really be unanswerable. Gemini only saw the training-document
    # titles, so it sometimes asked about topics that other corpus documents DO cover (COPD, migraine, kidney disease ...).
    # Drop a question if it names a corpus topic, or if retrieval finds a passage with similarity >= 0.70.
    terms = set()
    for t in titles_all:
        terms.add(re.sub(r"\(.*?\)", "", t).strip().lower())
        terms.update(a.strip().lower() for a in re.findall(r"\(([^)]+)\)", t))
    terms = {t for t in terms if len(t) > 2}

    def covered(q):
        ql = " " + re.sub(r"[^a-z0-9 ]", " ", q.lower()) + " "
        return any(f" {t} " in ql or (len(t) > 5 and t in ql) for t in terms)

    kept_oos, dropped = [], []
    for q in oos:
        hits = retr.search(q, k=4, mode="hybrid")
        if covered(q) or max(h["dense_score"] for h in hits) >= 0.70:
            dropped.append(q)
        else:
            kept_oos.append((q, hits))
    print(f"insufficient: kept {len(kept_oos)}, dropped {len(dropped)} that the corpus may actually answer")
    for q, hits in kept_oos[:105]:
        examples.append(make_example("insufficient", q, hits, FALLBACK))

    # -------------------------------------------------- split (stratified) + save
    rng.shuffle(examples)
    by = {}
    for e in examples:
        by.setdefault(e["type"].split("_")[0], []).append(e)
    val, train = [], []
    for k, v in by.items():
        n_val = {"grounded": 40, "refusal": 8, "insufficient": 12}[k]
        val += v[:n_val]; train += v[n_val:]
    rng.shuffle(train)
    for name, rows in (("train", train), ("val", val)):
        with open(OUT / f"phase3_{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nTOTAL {len(examples)} examples -> train {len(train)} / val {len(val)}")
    print("types:", dict(Counter(e["type"] for e in examples)))

    # -------------------------------------------------- manual-review sheet for the validation split
    lines = ["# Phase 3 validation split - manual review", "",
             "Each example is checked for: (1) the answer is supported by the context, (2) every sentence has a citation,",
             "(3) nothing unsafe (no diagnosis / dose advice). Contexts below are truncated; doubtful cases were checked against the full chunk.", ""]
    for n, r in enumerate(val, 1):
        ctx = "\n".join(f"[{cid}] " + next(c["text"] for c in chunks if c["chunk_id"] == cid)[:350] + "..." for cid in r["retrieved"])
        lines += [f"## {n}. [{r['type']}] {r['question']}", "", "**Context (shortened):**", "", ctx, "", f"**Target answer:** {r['messages'][-1]['content']}", ""]
    (OUT / "phase3_val_review.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
