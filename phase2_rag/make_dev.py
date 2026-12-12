"""Build a small DEV set used ONLY to choose the similarity threshold (never for reporting results).

  * 24 answerable questions drafted by Gemini from chunks of the TRAINING documents (not benchmark documents)
  * 12 out-of-scope questions (6 unrelated to health, 6 health-related but not in the corpus), hand-written and
    different from the benchmark ones.
Run:  python phase2_rag/make_dev.py
"""
import json, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "phase2_rag")); sys.path.insert(0, str(ROOT / "shared"))
from ingest import load_chunks, PROC
from make_benchmark import PROMPT
import gemini_client

OOS = ["What is the tallest mountain in the world?", "How do I bake sourdough bread?", "Who wrote the play Hamlet?",
       "Explain how a car engine works.", "What is the best programming language for beginners?", "How many players are on a football team?",
       "What are the symptoms of appendicitis?", "How is leprosy treated?", "What is chickenpox and how does it spread?",
       "What are gallstones?", "How is scabies treated?", "What conditions is homeopathy claimed to cure?"]

chunks = load_chunks()
split = json.load(open(PROC / "doc_split.json"))
rng = random.Random(11)
pool = [c for c in chunks if c["doc_id"] in split["train_docs"] and 70 <= c["n_words"] <= 230]
picked = rng.sample(pool, 24)
dev = []
for i in range(0, len(picked), 6):
    batch = picked[i:i + 6]
    text = "\n\n".join(f"### chunk_id: {c['chunk_id']}\n{c['text']}" for c in batch)
    for item in gemini_client.ask(PROMPT.format(passages=text), tag="dev-v1"):
        dev.append({"type": "answerable", "question": item["question"], "source_chunk": item["chunk_id"]})
dev += [{"type": "out_of_scope", "question": q} for q in OOS]
json.dump(dev, open(PROC / "dev_questions.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(len(dev), "dev questions")
