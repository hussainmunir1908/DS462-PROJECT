"""Small Gemini wrapper used for synthetic data generation and LLM-as-a-judge.

Features: disk cache (same prompt -> no new request), client-side rate limiting, retry with backoff,
automatic fallback across models when a daily quota is exhausted:
    gemini-3.5-flash-lite  ->  gemini-3.1-flash-lite  ->  gemma-4-31b-it
The API key is read from .env (GEMINI_API_KEY) and is never printed or logged.
"""
import hashlib, json, os, re, time
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "cache" / "gemini"
CACHE.mkdir(parents=True, exist_ok=True)
load_dotenv(ROOT / ".env")

MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemma-4-31b-it"]
MIN_INTERVAL = {"gemini-3.5-flash-lite": 4.5, "gemini-3.1-flash-lite": 4.5, "gemma-4-31b-it": 6.0}   # seconds (free tier 15 RPM)
_last_call, _dead = {}, set()          # last request time per model / models whose daily quota is used up
_client = None


def _get_client():
    global _client
    if _client is None:
        from google import genai
        _client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return _client


def _parse_json(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"(\[.*\]|\{.*\})", text, re.S)
        if m:
            return json.loads(m.group(1))
        raise


def ask(prompt, json_output=True, temperature=0.4, models=None, tag=""):
    """Return the model reply (parsed JSON if json_output). Cached on disk by (prompt, temperature, tag)."""
    key = hashlib.sha256(f"{prompt}|{temperature}|{json_output}|{tag}".encode()).hexdigest()[:24]
    f = CACHE / f"{key}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))["reply"]
    from google.genai import types
    last_err = None
    for model in (models or MODELS):
        if model in _dead:
            continue
        for attempt in range(4):
            wait = MIN_INTERVAL[model] - (time.time() - _last_call.get(model, 0))
            if wait > 0:
                time.sleep(wait)
            _last_call[model] = time.time()
            try:
                cfg = types.GenerateContentConfig(temperature=temperature)
                if json_output and not model.startswith("gemma"):
                    cfg.response_mime_type = "application/json"
                text = _get_client().models.generate_content(model=model, contents=prompt, config=cfg).text
                reply = _parse_json(text) if json_output else text.strip()
                f.write_text(json.dumps({"model": model, "reply": reply}, ensure_ascii=False), encoding="utf-8")
                return reply
            except Exception as e:                                   # rate limit / quota / bad JSON
                last_err = e
                msg = str(e)
                if "PerDay" in msg or "per day" in msg.lower() or ("RESOURCE_EXHAUSTED" in msg and "limit: 0" in msg):
                    _dead.add(model); break                          # daily quota gone -> next model
                time.sleep(8 * (attempt + 1) if "429" in msg or "RESOURCE_EXHAUSTED" in msg else 2)
    raise RuntimeError(f"all Gemini models failed; last error: {str(last_err)[:200]}")
