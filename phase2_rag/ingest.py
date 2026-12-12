"""Phase 2 - Step 1: ingestion, cleaning and chunking.

Reads data/corpus/*.json (one file per WHO / MedlinePlus page, already split into sections) and produces
overlapping chunks that keep their metadata:  chunk_id, doc_id, title, source_org, url, section, page, text.

Cleaning (noisy web-page artifacts):
  * drop link-list sections (e.g. MedlinePlus "Start Here", "Patient Handouts", anything with "Also in Spanish")
  * drop sentences already seen in the same document (WHO repeats its "Key facts" text twice)
  * strip URLs, citation marks like [1], and extra whitespace
Chunking: sentence-aware, ~CHUNK_WORDS words per chunk with OVERLAP_WORDS words repeated at the start of the
next chunk, so an answer that straddles a boundary is not cut in half. Chunks never cross section boundaries
(this is what makes retrieval "section-aware").

Run:  python phase2_rag/ingest.py [chunk_words overlap_words]
"""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "corpus"
PROC = ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)

CHUNK_WORDS, OVERLAP_WORDS, MIN_WORDS = 200, 40, 30
CHARS_PER_PAGE = 3000                       # web pages have no real pages -> virtual page = every ~3000 characters
BAD_HEADINGS = ("start here", "patient handouts", "journal articles", "find an expert", "related issues",
                "specifics", "statistics and research", "clinical trials", "latest news", "health check tools",
                "learn more", "see, play and learn", "videos")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])")


def clean_text(t: str) -> str:
    t = re.sub(r"https?://\S+", "", t)
    t = re.sub(r"\[\d+(?:[,–-]\s*\d+)*\]", "", t)         # citation marks [1], [2-4]
    t = re.sub(r"\s\(\d{1,2}(?:\s*[,–-]\s*\d{1,2})*\)", "", t)   # WHO footnote marks like " (1)" or " (2,3)"
    t = re.sub(r"\s+([.,;:%)])", r"\1", t)
    t = re.sub(r"\(\s+", "(", t)
    return re.sub(r"\s+", " ", t).strip()


def is_junk_section(heading: str, text: str) -> bool:
    h = heading.lower()
    return (any(h.startswith(b) for b in BAD_HEADINGS) or "also in spanish" in text.lower()
            or text.count("(Mayo Foundation") + text.count("(American Academy") >= 1)


def clean_document(doc):
    """-> list of (section_heading, [sentences]) after removing junk sections and duplicate sentences."""
    seen, out = set(), []
    for sec in doc["sections"]:
        if is_junk_section(sec["heading"], sec["text"]):
            continue
        sents = []
        for s in SENT_SPLIT.split(clean_text(sec["text"])):
            key = re.sub(r"\W+", " ", s.lower()).strip()
            if len(s.split()) >= 4 and key not in seen:
                seen.add(key); sents.append(s)
        if sents:
            heading = "Key facts" if sec["heading"].lower() in ("overview", "summary") and sents[0].startswith("Key facts") else sec["heading"]
            out.append((heading, sents))
    return out


def chunk_sentences(sents, chunk_words, overlap_words):
    """Greedily pack sentences into chunks of ~chunk_words words; start each new chunk with the last
    sentences of the previous one (about overlap_words words) as overlap."""
    chunks, cur, n = [], [], 0
    pieces = []                                              # a "sentence" with no punctuation (bullet lists) can be huge:
    for s in sents:                                          # cut it into word windows so no chunk explodes
        words = s.split()
        pieces += [s] if len(words) <= chunk_words else [" ".join(words[i:i + chunk_words]) for i in range(0, len(words), chunk_words)]
    for s in pieces:
        w = len(s.split())
        if cur and n + w > chunk_words:
            chunks.append(cur)
            keep, k = [], 0
            for prev in reversed(cur):                       # build the overlap from the tail of the previous chunk
                if k >= overlap_words or len(prev.split()) > 2 * overlap_words:   # never copy a huge piece as "overlap"
                    break
                keep.insert(0, prev); k += len(prev.split())
            cur, n = keep, k
        cur.append(s); n += w
    if cur and (not chunks or sum(len(x.split()) for x in cur) > overlap_words + 5):   # skip a tail that is only overlap
        chunks.append(cur)
    return [" ".join(c) for c in chunks]


def build_chunks(chunk_words=CHUNK_WORDS, overlap_words=OVERLAP_WORDS):
    all_chunks = []
    for f in sorted(CORPUS.glob("*.json")):
        doc = json.load(open(f, encoding="utf-8"))
        n_id, char_pos = 0, 0
        for heading, sents in clean_document(doc):
            for text in chunk_sentences(sents, chunk_words, overlap_words):
                if len(text.split()) < MIN_WORDS:
                    continue
                n_id += 1
                all_chunks.append({
                    "chunk_id": f"{doc['doc_id']}_Chunk{n_id}", "doc_id": doc["doc_id"], "title": doc["title"],
                    "source_org": doc["source_org"], "url": doc["url"], "section": heading,
                    "page": char_pos // CHARS_PER_PAGE + 1, "text": text, "n_words": len(text.split())})
                char_pos += len(text)
    return all_chunks


def save(chunks, path):
    with open(path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")


def load_chunks(path=None):
    path = path or PROC / "chunks.jsonl"
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    cw = int(sys.argv[1]) if len(sys.argv) > 1 else CHUNK_WORDS
    ow = int(sys.argv[2]) if len(sys.argv) > 2 else OVERLAP_WORDS
    chunks = build_chunks(cw, ow)
    out = PROC / ("chunks.jsonl" if (cw, ow) == (CHUNK_WORDS, OVERLAP_WORDS) else f"chunks_{cw}_{ow}.jsonl")
    save(chunks, out)
    docs = {c["doc_id"] for c in chunks}
    words = [c["n_words"] for c in chunks]
    print(f"{len(chunks)} chunks from {len(docs)} documents -> {out.name}")
    print(f"words/chunk: min={min(words)} mean={sum(words)/len(words):.0f} max={max(words)}")
    from collections import Counter
    print("sections:", Counter(c["section"] for c in chunks).most_common(12))
    print("per org:", Counter(c["source_org"] for c in chunks))
