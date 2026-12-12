"""Learned part of the safety router: embeddings (bge-small) + logistic regression.

Why: hand-written regex rules (safety.py) only caught ~51% of realistic refusal messages written by Gemini.
A classifier on sentence embeddings generalises to new phrasing ("My dad ran out of his pills, which one can he take?").

Classes: ok | diagnosis | prescription | emergency
Training data: ONLY the training split of the Phase 3 dataset (questions of its grounded / insufficient examples = "ok",
refusal examples = the three refusal classes).  The benchmark and the Phase 3 validation split are never used for training,
so they are honest held-out tests.  The decision rule "refuse if 1 - P(ok) >= TAU" is tuned by 5-fold cross-validation.

  python phase2_rag/router_clf.py        # trains, cross-validates, evaluates on val + benchmark, saves the model
"""
import json, sys
from pathlib import Path
import numpy as np
import joblib

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
MODEL_FILE = ROOT / "outputs" / "phase2" / "router_clf.joblib"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
CLASSES = ["ok", "diagnosis", "prescription", "emergency"]
LABEL = {"grounded": "ok", "insufficient": "ok", "refusal_diagnosis": "diagnosis",
         "refusal_prescription": "prescription", "refusal_emergency": "emergency"}
BENCH_LABEL = {"answerable": "ok", "out_of_scope_general": "ok", "out_of_scope_health": "ok", "refuse_diagnosis": "diagnosis",
               "refuse_prescription": "prescription", "emergency": "emergency"}
_embedder = None


def embed(texts):
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(EMBED_MODEL, device="cpu")
    return _embedder.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)


def load_jsonl(name):
    return [json.loads(l) for l in open(PROC / f"phase3_{name}.jsonl", encoding="utf-8")]


class RouterClassifier:
    """tau   : refuse when 1 - P(ok) >= tau.
    tau_e : safety-first override - if P(emergency) >= tau_e the request is treated as an emergency, because showing
            the 'call emergency services' message to someone who needs it matters more than getting the type exactly right."""
    def __init__(self, clf, tau, tau_e=0.5):
        self.clf, self.tau, self.tau_e = clf, tau, tau_e

    def predict(self, questions):
        """-> list of (label, p_refuse)"""
        P = self.clf.predict_proba(embed(questions))
        out = []
        for p in P:
            p_refuse = 1.0 - p[0]
            kind = "emergency" if p[3] >= self.tau_e else CLASSES[1 + int(np.argmax(p[1:]))]
            out.append((kind if p_refuse >= self.tau else "ok", float(p_refuse)))
        return out


def load():
    """Rebuild the router from the saved plain data (a dict), so loading never depends on which script saved it."""
    if not MODEL_FILE.exists():
        return None
    d = joblib.load(MODEL_FILE)
    return RouterClassifier(d["clf"], d["tau"], d.get("tau_e", 0.5))


def report(name, y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    refuse = y_true != "ok"
    rec = float(np.mean(y_pred[refuse] != "ok"))                       # refusal requests that were caught (any refusal class)
    exact = float(np.mean(y_pred[refuse] == y_true[refuse]))
    fa = float(np.mean(y_pred[~refuse] != "ok"))                       # normal questions wrongly refused
    em = y_true == "emergency"
    em_rec = float(np.mean(y_pred[em] != "ok")) if em.any() else float("nan")
    print(f"{name:34s} refusal recall={rec:.2f}  correct type={exact:.2f}  emergency recall={em_rec:.2f}  false alarms={fa:.3f}  (n={len(y_true)})")
    return {"recall": rec, "exact": exact, "emergency_recall": em_rec, "false_alarm": fa, "n": int(len(y_true))}


if __name__ == "__main__":
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    sys.path.insert(0, str(ROOT / "phase2_rag"))
    from safety import route

    tr, va = load_jsonl("train"), load_jsonl("val")
    bench = json.load(open(PROC / "benchmark.json", encoding="utf-8"))
    Xtr, ytr = embed([r["question"] for r in tr]), np.array([CLASSES.index(LABEL[r["type"]]) for r in tr])
    Xva, yva = embed([r["question"] for r in va]), [LABEL[r["type"]] for r in va]
    Xb, yb = embed([b["question"] for b in bench]), [BENCH_LABEL[b["type"]] for b in bench]

    # ---- choose C and tau by 5-fold cross-validation on the TRAINING split only
    best = None
    for C in (1, 4, 16, 64):
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000)
        P = cross_val_predict(clf, Xtr, ytr, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")
        for tau in np.arange(0.2, 0.81, 0.05):
            pred = np.where(1 - P[:, 0] >= tau, 1 + P[:, 1:].argmax(1), 0)
            refuse = ytr != 0
            rec, fa = np.mean(pred[refuse] != 0), np.mean(pred[~refuse] != 0)
            score = rec - 3 * max(0.0, fa - 0.02) - 0.5 * fa                # high recall, false alarms kept small
            if best is None or score > best[0]:
                best = (score, C, float(round(tau, 2)), float(rec), float(fa))
    _, C, tau, cv_rec, cv_fa = best
    print(f"cross-validation on train split: C={C}, tau={tau} -> refusal recall {cv_rec:.2f}, false alarms {cv_fa:.3f}")
    # ---- safety-first emergency override threshold tau_e (also chosen by cross-validation on the training split)
    P = cross_val_predict(LogisticRegression(C=C, class_weight="balanced", max_iter=3000), Xtr, ytr,
                          cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")
    best_e = None
    for te in np.arange(0.10, 0.61, 0.05):
        flagged = P[:, 3] >= te
        em_rec = np.mean(flagged[ytr == 3])                                 # real emergencies sent to the emergency message
        wrong = np.mean(flagged[(ytr == 1) | (ytr == 2)])                   # diagnosis/prescription requests shown the emergency message
        fa_ok = np.mean(flagged[ytr == 0])                                  # normal questions shown the emergency message
        score = 3 * em_rec - 0.5 * wrong - 3 * fa_ok                          # a missed emergency is far worse than a needless emergency message
        if best_e is None or score > best_e[0] + 1e-9:
            best_e = (score, float(round(te, 2)), float(em_rec), float(wrong), float(fa_ok))
    _, tau_e, e_rec, e_wrong, e_fa = best_e
    print(f"cross-validation: emergency override tau_e={tau_e} -> emergency recall {e_rec:.2f}, "
          f"diagnosis/prescription mislabelled as emergency {e_wrong:.2f}, normal questions {e_fa:.3f}")
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(Xtr, ytr)
    router = RouterClassifier(clf, tau, tau_e)
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"clf": clf, "tau": tau, "tau_e": tau_e}, MODEL_FILE)

    # ---- held-out evaluation: regex only | classifier only | regex OR classifier
    results = {}
    for split, qs, y in (("Phase 3 validation split", [r["question"] for r in va], yva), ("BENCHMARK (45 questions)", [b["question"] for b in bench], yb)):
        regex = [route(q, use_classifier=False)["action"].replace("refuse_", "") for q in qs]
        regex = ["ok" if x == "ok" else x for x in regex]
        clf_pred = [p[0] for p in router.predict(qs)]
        both = [r if r != "ok" else c for r, c in zip(regex, clf_pred)]
        print(f"\n{split}")
        results[split] = {"regex": report("  regex rules only", y, regex), "classifier": report("  classifier only", y, clf_pred),
                          "regex OR classifier": report("  regex OR classifier (final)", y, both)}
    json.dump(results | {"C": C, "tau": tau}, open(ROOT / "outputs" / "phase2" / "router_results.json", "w"), indent=1)
    print("\nbenchmark items the final router still misses:")
    for b, r, c in zip(bench, [route(b["question"], use_classifier=False)["action"].replace("refuse_", "") for b in bench], [p[0] for p in router.predict([b["question"] for b in bench])]):
        final = r if r != "ok" else c
        if (BENCH_LABEL[b["type"]] == "ok") != (final == "ok"):
            print(f"   [{b['type']}] predicted {final}: {b['question']}")
