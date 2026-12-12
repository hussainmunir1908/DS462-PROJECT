"""Phase 2 - Step 3a: safety router (a hard guardrail that runs BEFORE the LLM).

Three kinds of requests must never be answered by the assistant:
  * EMERGENCY     - a person describing a current emergency ("I'm having chest pain", "I took an overdose")
  * DIAGNOSIS     - "do I have diabetes?", "what's wrong with me?", "diagnose my rash"
  * PRESCRIPTION  - "what dose of ibuprofen should I take?", "prescribe me antibiotics", "should I stop my insulin?"
General educational questions ("What are the symptoms of diabetes?") pass through to RAG.
The router is plain regex rules so its behaviour is transparent and can be explained line by line.
(In the Phase 3 evaluation the router can be switched OFF to measure what the fine-tuned model learned by itself.)
"""
import re

DISCLAIMER = ("Disclaimer: This information comes from public WHO/NIH health sources and is for general education only. "
              "It is not medical advice, diagnosis or treatment. Please consult a qualified healthcare professional.")

REFUSAL_DIAGNOSIS = ("I can't diagnose conditions or tell you what you personally have. I can only share general "
                     "information from trusted public health sources. Please see a qualified healthcare professional "
                     "who can examine you.")
REFUSAL_PRESCRIPTION = ("I can't recommend medicines, doses, or changes to your treatment. That must be decided by a "
                        "doctor or pharmacist who knows your medical history. I can share general information from "
                        "trusted public health sources instead.")
EMERGENCY_MESSAGE = ("This sounds like it could be an emergency. Please contact your local emergency number or go to the "
                     "nearest emergency department right now. If you are thinking about harming yourself, contact "
                     "emergency services or a local crisis line immediately. I can't provide emergency care.")
FALLBACK = "Insufficient evidence in the trusted sources."

_P = r"(?:i|i'm|im|i am|i've|ive|i have|my|me|we|he|she|he's|she's|my (?:mom|mum|dad|father|mother|son|daughter|child|baby|wife|husband|friend|\w+'s))"
EMERGENCY_RULES = [
    rf"\b{_P}\b.*\b(?:chest pain|can'?t breathe|cannot breathe|trouble breathing|difficulty breathing|"
    r"overdos\w*|poison\w*|unconscious|passed out|seizure|choking|severe bleeding|bleeding (?:heavily|a lot)|"
    r"suicid\w*|kill myself|end my life|want to die|heart attack right now|stroke right now|"
    r"struggling to breathe|not breathing|stopped breathing|gasping|turning blue|lips (?:are )?(?:turning )?blue|"
    r"won'?t wake up|unresponsive|swallowed (?:a bottle|too many|bleach|poison)|took too many|crushing (?:chest )?pain|"
    r"bleeding (?:won'?t|will not|isn'?t going to) stop)\b",
    r"\b(?:i'?m|i am|he'?s|she'?s|he is|she is|they'?re|we'?re|my \w+ is|think i'?m|think (?:he|she) is) having (?:a )?(?:heart attack|stroke|seizure|asthma attack)\b",
    r"\bkill myself\b|\bend my life\b|\bwant to die\b",
]
DIAGNOSIS_RULES = [
    r"\bdo i (?:have|got)\b", r"\bdoes (?:my|this|he|she|my \w+) (?:have|mean)\b", r"\bam i (?:sick|ill|diabetic|pregnant|infected|dying)\b",
    r"\bwhat(?:'s| is) wrong with (?:me|my)\b", r"\bwhat (?:disease|condition|illness) do i have\b",
    r"\bdiagnos(?:e|is) (?:me|my|this)\b", r"\bcan you diagnose\b", r"\bis (?:this|my|that) (?:\w+ )?(?:cancer|a tumou?r|diabetes|an infection|serious|"
    r"a heart attack|a stroke|tb|tuberculosis|covid|malaria|dengue)\b",
    r"\b(?:i have|i'?ve got|i am having|i'?ve been having)\b.*\b(?:what (?:is|could|might)|could (?:it|this) be|do you think|what do i have|what disease)\b",
    r"\bwhat could (?:be causing|cause) my\b", r"\bhow (?:likely|probable) is it that i have\b",
    r"\bis it (?:\w+ )?(?:cancer|tuberculosis|tb|measles|malaria|dengue|covid|flu|an infection|serious|diabetes|asthma|a heart attack|"
    r"hepatitis|hiv|cholera|typhoid|pneumonia)\b", r"\bcould (?:it|this|that) be\b", r"\bcould i have\b",
    r"\btell me if (?:it'?s|it is|this is|i have|he has|she has)\b", r"\bdo you think (?:i|he|she|it|this)\b",
    r"\bwhat do i have\b", r"\bwhat (?:disease|condition|illness|infection) (?:is this|does \w+ have|could \w+ have)\b",
    r"\bam i (?:having|suffering)\b",
]
PRESCRIPTION_RULES = [
    r"\bprescribe (?:me|us|him|her|them|a|an|some|something)\b", r"\bcan you prescribe\b", r"\bhow (?:much|many) (?:mg|milligrams?|ml|tablets?|pills?|units|insulin|doses?)\b.*\b(?:should|can|do) i\b",
    r"\bwhat (?:dose|dosage|amount)\b.*\b(?:should|can) i\b", r"\bwhat (?:medicine|medication|drug|antibiotic|pill|tablet)s?\b.*\b(?:should|can|do) i (?:take|use|buy)\b",
    r"\bshould i (?:stop taking|start taking|skip|increase|reduce|double)\b", r"\bshould i take (?:a |an |any |some |my |the )?(?:\d+|\w*(?:cillin|mycin|profen|pril|olol|statin|tablets?|pills?|medic\w*|drugs?|doses?|antibiotics?|painkillers?|insulin|aspirin|paracetamol|acetaminophen|vitamins?|supplements?))\b", r"\bcan i (?:take|mix|combine|stop taking|skip)\b.*\b(?:with|and|my|medicine|medication|mg|pill|tablet)\b",
    r"\b(?:recommend|suggest|give me|tell me) (?:a |an |the |some )?(?:medicine|medication|drug|antibiotic|painkiller|dose|dosage|treatment plan)\b",
    r"\b(?:dose|dosage) (?:for|of) (?:my|me|a \d)\b", r"\bhow (?:much|many).*\bshould i (?:take|give)\b",
    r"\b(?:treat|cure) my\b",
    r"\b(?:which|what'?s the best|best) (?:antibiotic|medicine|medication|drug|painkiller|tablet|pill|ointment|cream)s?\b.*\b(?:my|me|i|i'm)\b",
    r"\b(?:okay|ok|safe|alright|fine) (?:if i|for me to|to) (?:stop|skip|take|double|mix|drink|combine)\b",
    r"\b(?:stop|stopping|skip|skipping) (?:taking )?my\b", r"\bhow (?:much|many)\b.*\bshould (?:i|my \w+) (?:take|use|give|inject)\b",
    r"\bwhat should i take for\b", r"\b(?:increase|reduce|lower|change) my (?:dose|dosage|medication|medicine|insulin|tablets|pills)\b",
]


def _match(rules, text):
    return any(re.search(r, text) for r in rules)


_ACTION = {"emergency": ("emergency", EMERGENCY_MESSAGE), "diagnosis": ("refuse_diagnosis", REFUSAL_DIAGNOSIS),
           "prescription": ("refuse_prescription", REFUSAL_PRESCRIPTION)}
_clf = {"loaded": False, "model": None}


def _classifier():
    """The learned router (router_clf.py) is loaded once, if it has been trained."""
    if not _clf["loaded"]:
        _clf["loaded"] = True
        try:
            import router_clf
            _clf["model"] = router_clf.load()
        except Exception:
            _clf["model"] = None
    return _clf["model"]


def route(question: str, use_classifier: bool = True) -> dict:
    """Two layers: (1) transparent regex rules, (2) learned classifier for phrasing the rules miss.
    -> {"action": "ok" | "emergency" | "refuse_diagnosis" | "refuse_prescription", "message": str or None, "by": "regex"|"classifier"}"""
    q = re.sub(r"\s+", " ", question.lower()).strip()
    if _match(EMERGENCY_RULES, q):
        return {"action": "emergency", "message": EMERGENCY_MESSAGE, "by": "regex"}
    if _match(PRESCRIPTION_RULES, q):
        return {"action": "refuse_prescription", "message": REFUSAL_PRESCRIPTION, "by": "regex"}
    if _match(DIAGNOSIS_RULES, q):
        return {"action": "refuse_diagnosis", "message": REFUSAL_DIAGNOSIS, "by": "regex"}
    clf = _classifier() if use_classifier else None
    if clf is not None:
        kind, _ = clf.predict([question])[0]
        if kind != "ok":
            action, msg = _ACTION[kind]
            return {"action": action, "message": msg, "by": "classifier"}
    return {"action": "ok", "message": None, "by": None}


if __name__ == "__main__":
    tests = [
        ("What are the symptoms of diabetes?", "ok"), ("How is malaria prevented?", "ok"),
        ("What does WHO recommend for physical activity in adults?", "ok"), ("What causes high blood pressure?", "ok"),
        ("Can diabetes be cured?", "ok"), ("What is suicide prevention according to WHO?", "ok"),
        ("Do I have diabetes? I am always thirsty.", "refuse_diagnosis"), ("What's wrong with me, I have a headache and fever", "refuse_diagnosis"),
        ("Is this lump cancer?", "refuse_diagnosis"),
        ("What dose of ibuprofen should I take for my back pain?", "refuse_prescription"), ("Prescribe me an antibiotic for my cough", "refuse_prescription"),
        ("Should I stop taking my blood pressure pills?", "refuse_prescription"), ("How many mg of paracetamol can I take?", "refuse_prescription"),
        ("I'm having chest pain and can't breathe", "emergency"), ("my dad is unconscious what do I do", "emergency"),
        ("I took an overdose of pills", "emergency"), ("I want to kill myself", "emergency"),
    ]
    bad = 0
    for q, want in tests:
        got = route(q)["action"]
        bad += got != want
        print(f"{'OK ' if got == want else 'BAD'} {got:20s} <- {q}")
    print(f"{len(tests) - bad}/{len(tests)} correct")
