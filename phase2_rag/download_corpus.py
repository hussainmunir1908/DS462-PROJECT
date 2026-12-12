"""Download trusted public health pages (WHO fact sheets + MedlinePlus/NIH) and
save each one as a structured JSON: {doc_id, title, source_org, url, sections:[{heading, text}]}.

Run:  python phase2_rag/download_corpus.py
Output: data/corpus/<doc_id>.json  (pages that fail are skipped and reported)
"""
import json, re, time, sys
from pathlib import Path
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "corpus"
OUT.mkdir(parents=True, exist_ok=True)
HEADERS = {"User-Agent": "Mozilla/5.0 (university-project; educational use)"}

WHO_SLUGS = [
    "diabetes", "hypertension", "cardiovascular-diseases-(cvds)", "asthma", "tuberculosis",
    "malaria", "dengue-and-severe-dengue", "influenza-(seasonal)", "hepatitis-b", "hepatitis-c",
    "hiv-aids", "depression", "healthy-diet", "physical-activity", "tobacco",
    "obesity-and-overweight", "anaemia", "cancer", "breast-cancer", "cervical-cancer",
    "chronic-obstructive-pulmonary-disease-(copd)", "measles", "cholera", "rabies", "typhoid",
    "pneumonia", "diarrhoeal-disease", "salt-reduction", "mental-disorders", "suicide",
    "alcohol", "oral-health", "antimicrobial-resistance", "noncommunicable-diseases",
    "dementia", "epilepsy", "stroke-cerebrovascular-accident", "coronavirus-disease-(covid-19)",
    "immunization-coverage", "sexually-transmitted-infections-(stis)", "poliomyelitis",
    "food-safety", "drowning", "road-traffic-injuries", "falls", "ageing-and-health",
    "adolescent-mental-health", "hearing-loss", "blindness-and-visual-impairment", "malnutrition",
]
MEDLINE_SLUGS = [
    "diabetes", "highbloodpressure", "heartattack", "stroke", "asthma", "copd", "flu",
    "covid19", "tuberculosis", "pneumonia", "depression", "anxiety", "cholesterol",
    "kidneydiseases", "arthritis", "backpain", "migraine", "allergy", "anemia",
    "dehydration", "fever", "headache", "heartdiseases", "obesity", "pregnancy",
    "sleepdisorders", "thyroiddiseases", "urinarytractinfections", "vaccines", "firstaid",
]


def clean(t: str) -> str:
    t = re.sub(r"\s+", " ", t).strip()
    return t


def extract_sections(container, title):
    """Walk h2/h3/p/li in document order; every heading starts a new section."""
    sections, cur = [], {"heading": "Overview", "parts": []}
    for el in container.find_all(["h2", "h3", "p", "li"]):
        txt = clean(el.get_text(" "))
        if not txt:
            continue
        if el.name in ("h2", "h3"):
            if cur["parts"]:
                sections.append(cur)
            cur = {"heading": txt[:100], "parts": []}
        else:
            if len(txt) > 25:           # drop nav crumbs / tiny fragments
                cur["parts"].append(txt)
    if cur["parts"]:
        sections.append(cur)
    out = []
    for s in sections:
        text = " ".join(s["parts"])
        if len(text) > 150:
            out.append({"heading": s["heading"], "text": text})
    return out


def fetch(url):
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    return BeautifulSoup(r.text, "html.parser")


def grab(doc_id, url, org):
    soup = fetch(url)
    for bad in soup(["script", "style", "nav", "footer", "header", "aside", "form"]):
        bad.decompose()
    h1 = soup.find("h1")
    title = clean(h1.get_text()) if h1 else doc_id
    container = (soup.find("article") or soup.find("main") or soup.body)
    sections = extract_sections(container, title)
    if sum(len(s["text"]) for s in sections) < 1500:
        raise ValueError("too little text")
    (OUT / f"{doc_id}.json").write_text(
        json.dumps({"doc_id": doc_id, "title": title, "source_org": org, "url": url,
                    "sections": sections}, ensure_ascii=False, indent=1), encoding="utf-8")
    return title, sum(len(s["text"]) for s in sections)


if __name__ == "__main__":
    jobs = [(f"WHO_{s.split('-(')[0].replace('-', '_')}", f"https://www.who.int/news-room/fact-sheets/detail/{s}", "WHO") for s in WHO_SLUGS]
    jobs += [(f"MLP_{s}", f"https://medlineplus.gov/{s}.html", "MedlinePlus (NIH)") for s in MEDLINE_SLUGS]
    ok, failed = 0, []
    for doc_id, url, org in jobs:
        try:
            title, n = grab(doc_id, url, org)
            ok += 1
            print(f"OK   {doc_id:40s} {n:6d} chars  {title[:50]}")
        except Exception as e:
            failed.append(doc_id)
            print(f"FAIL {doc_id:40s} {e}")
        time.sleep(0.7)   # be polite to the servers
    print(f"\n{ok} saved, {len(failed)} failed: {failed}")
