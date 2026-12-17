"""NewsSense AI web app (FastAPI).

The website runs ONE model: the best one found in our comparison (highest validation macro-F1).
The other models remain in the Results page as the evidence for that choice.

Run from the project folder:   python -m uvicorn app.main:app --port 8000
Then open http://localhost:8000          (API documentation: http://localhost:8000/docs)
"""
import csv
import io
import random
import shutil
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from newssense import models as M  # noqa: E402
from newssense.config import CLASS_NAMES, DATA_DIR, METRICS_PATH, MODELS_DIR, SELECTED_PATH, THRESHOLDS_PATH, ensure_dirs  # noqa: E402
from newssense.evaluate import compute_metrics, fit_temperature  # noqa: E402
from newssense.insights import story_insights, trending_entities  # noqa: E402
from newssense.text import clean_text  # noqa: E402
from app import db  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"
S = {"model": None, "family": None, "problems": {}, "metrics": {}, "stream": None, "splits": None, "vectorizer": None}
retrain_lock = threading.Lock()
BERT_EVAL_N = 2000          # validation articles used to compare BERT versions on a laptop CPU


@asynccontextmanager
async def lifespan(_app):
    startup()
    yield


app = FastAPI(title="NewsSense AI", version="2.0", lifespan=lifespan,
              description="News classification with the best model from our comparison and confidence-based human review.")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


# ------------------------------------------------------------------ start-up: load the deployed model only
def ranked_families():
    """Model families ordered by validation macro-F1 (best first), as measured by scripts/train.py."""
    fams = S["metrics"].get("families", {})
    return sorted(fams, key=lambda f: fams[f]["val_macro_f1"], reverse=True)


def startup():
    ensure_dirs()
    db.init()
    S["metrics"] = M.load_json(METRICS_PATH)
    S["vectorizer"] = M.load_tfidf_vectorizer()
    selected = M.load_json(SELECTED_PATH)
    temps = {f: v["temperature"] for f, v in S["metrics"].get("families", {}).items()}
    for family in ranked_families():                      # best model first; fall back only if it cannot load
        seed_original_version(family, selected[family], temps.get(family, 1.0))
        active = db.query("SELECT * FROM model_versions WHERE family = ? AND active = 1 ORDER BY id DESC LIMIT 1", (family,))
        path = active[0]["path"] if active and Path(active[0]["path"]).exists() else None
        T = active[0]["temperature"] if active else temps.get(family, 1.0)
        try:
            S["model"] = M.load_family(family, selected[family], path, T or 1.0)
            S["family"] = family
            print(f"Deployed model: {family} ({selected[family]})")
            break
        except Exception as e:
            S["problems"][family] = str(e).splitlines()[0][:200]
            print(f"Could not load {family}: {S['problems'][family]}. Trying the next best model.")
    if S["family"] and db.get_setting("threshold_family") != S["family"]:
        db.set_setting("threshold", validated_threshold())
        db.set_setting("threshold_family", S["family"])
    test_path = DATA_DIR / "test_clean.csv"
    if test_path.exists():
        S["stream"] = pd.read_csv(test_path, keep_default_na=False)
    threading.Thread(target=lambda: story_insights("Warm-up sentence about Apple in Pakistan.", S["vectorizer"]), daemon=True).start()


def seed_original_version(family, key, T):
    if db.query("SELECT id FROM model_versions WHERE family = ? AND note = 'original'", (family,)):
        return
    r = M.load_json(M.result_path(key))
    path = MODELS_DIR / "bert" if family == "BERT" else MODELS_DIR / (f"{key}.joblib" if family == "TF-IDF + SVM" else f"{key}.bin")
    db.execute("INSERT INTO model_versions(created_at, family, path, n_feedback, val_accuracy, val_macro_f1, temperature, active, note) "
               "VALUES (?, ?, ?, 0, ?, ?, ?, 1, 'original')",
               (db.now(), family, str(path), r.get("val_accuracy"), r.get("val_macro_f1"), T))


def validated_threshold():
    return float(M.load_json(THRESHOLDS_PATH).get(S["family"], 0.9))


def get_threshold():
    return float(db.get_setting("threshold", None) or validated_threshold())


def require_model():
    if S["model"] is None:
        detail = "No trained model found. Double-click RUN_ME.bat (or run  python scripts/train.py) and restart the app."
        if S["problems"]:
            detail = "The trained models could not be loaded: " + "; ".join(f"{k}: {v}" for k, v in S["problems"].items())
        raise HTTPException(503, detail)


# ------------------------------------------------------------------ classification core
def predict(texts):
    """Calibrated probabilities from the deployed model, plus time per article in ms."""
    probs, ms = S["model"].timed_proba(texts)
    return probs, ms / max(1, len(texts))


def occlusion(text):
    """Word importance: how much the predicted section's probability drops when each word is removed."""
    words = text.split()[:120]
    base = S["model"].predict_proba([" ".join(words)])[0]
    target = int(base.argmax())
    variants = [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
    drops = base[target] - S["model"].predict_proba(variants)[:, target] if variants else np.array([])
    return {"family": S["family"], "target": target, "words": [{"w": w, "s": float(d)} for w, d in zip(words, drops)]}


def store_batch(source, texts, golds=None):
    probs, ms = predict(texts)
    t = get_threshold()
    items = []
    for i, text in enumerate(texts):
        p = probs[i]
        pred, conf = int(p.argmax()), float(p.max())
        status = "auto" if conf >= t else "pending"          # confidence-based routing
        gold = None if golds is None else int(golds[i])
        plist = [round(float(x), 5) for x in p]
        aid = db.add_article(source, text, gold, S["family"], pred, conf, t, {S["family"]: plist}, status)
        items.append({"id": aid, "text": text, "gold": gold, "model": S["family"], "predicted": pred, "confidence": conf,
                      "threshold": t, "status": status, "probs": plist})
    return items, ms


# ------------------------------------------------------------------ API
class ClassifyIn(BaseModel):
    text: str = Field(..., min_length=3, max_length=20000)


class StreamIn(BaseModel):
    n: int = Field(20, ge=1, le=200)


class BatchIn(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=500)


class ReviewIn(BaseModel):
    id: int
    label: int = Field(..., ge=0, le=3)


class SettingsIn(BaseModel):
    threshold: Optional[float] = Field(None, ge=0.25, le=0.99)


class InsightsIn(BaseModel):
    text: str = Field(..., min_length=3, max_length=20000)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/status")
def status():
    counts = {r["status"]: r["n"] for r in db.query("SELECT status, COUNT(*) AS n FROM articles GROUP BY status")}
    verified = db.query("SELECT COUNT(*) AS n FROM articles WHERE verified IS NOT NULL")[0]["n"]
    fams = S["metrics"].get("families", {})
    fam = fams.get(S["family"], {})
    ranked = ranked_families()
    deployed = None
    if S["family"]:
        r = M.load_json(M.result_path(fam.get("key", ""))) if fam else {}
        deployed = {"family": S["family"], "key": S["model"].key, "val_macro_f1": fam.get("val_macro_f1"),
                    "test_accuracy": r.get("test_accuracy"), "rank": ranked.index(S["family"]) + 1 if S["family"] in ranked else None,
                    "compared": len(ranked), "fallback": bool(ranked and ranked[0] != S["family"])}
    return {"deployed": deployed, "problems": S["problems"],
            "threshold": get_threshold() if S["family"] else None,
            "validated_threshold": validated_threshold() if S["family"] else None,
            "threshold_curve_val": fam.get("threshold_curve_val", []),
            "counts": {"auto": counts.get("auto", 0), "pending": counts.get("pending", 0), "reviewed": counts.get("reviewed", 0),
                       "total": sum(counts.values()), "verified": verified},
            "stream_available": S["stream"] is not None, "class_names": CLASS_NAMES,
            "target_accepted_accuracy": S["metrics"].get("target_accepted_accuracy", 0.98)}


@app.post("/api/classify")
def classify(body: ClassifyIn):
    require_model()
    text = clean_text(body.text)
    if len(text) < 3:
        raise HTTPException(422, "Paste a news headline or story with at least a few words.")
    items, ms = store_batch("manual", [text])
    item = items[0]
    item["latency_ms"] = ms
    t0 = time.perf_counter()
    item["explanation"] = occlusion(text)
    item["explanation"]["ms"] = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    item["insights"] = story_insights(text, S["vectorizer"])
    item["insights"]["ms"] = (time.perf_counter() - t0) * 1000
    return item


@app.post("/api/insights")
def insights(body: InsightsIn):
    """Named entities, TF-IDF keywords and an extractive summary for any text (not classified or stored)."""
    return story_insights(clean_text(body.text), S["vectorizer"])


@app.post("/api/stream")
def stream(body: StreamIn):
    """Replays random articles from the AG News test set as an incoming news feed (simulation)."""
    require_model()
    if S["stream"] is None:
        raise HTTPException(404, "test_clean.csv not found. Run  python scripts/train.py  first.")
    sample = S["stream"].sample(n=min(body.n, len(S["stream"])), random_state=random.randint(0, 10**6))
    items, ms = store_batch("stream", sample["text"].tolist(), sample["label"].tolist())
    return {"items": items, "latency_ms": ms,
            "trending": trending_entities([i["text"] for i in items], [i["predicted"] for i in items])}


@app.post("/api/batch")
def batch(body: BatchIn):
    require_model()
    texts = [t for t in (clean_text(x) for x in body.texts) if len(t) >= 3]
    if not texts:
        raise HTTPException(422, "No usable stories found. Put one story per line.")
    items, ms = store_batch("batch", texts)
    return {"items": items, "latency_ms": ms,
            "trending": trending_entities([i["text"] for i in items], [i["predicted"] for i in items])}


@app.get("/api/recent")
def recent(limit: int = 14):
    rows = db.query("SELECT id, text, predicted, confidence, status FROM articles ORDER BY id DESC LIMIT ?", (limit,))
    return {"items": [dict(r) for r in rows]}


@app.get("/api/queue")
def queue(limit: int = 100):
    rows = db.query("SELECT * FROM articles WHERE status = 'pending' ORDER BY confidence ASC, id DESC LIMIT ?", (limit,))
    items = []
    for r in rows:
        a = db.row_to_article(r)
        a["probs"] = next(iter(a["probs"].values()))          # probabilities of the model that routed it
        items.append(a)
    return {"items": items, "pending": db.query("SELECT COUNT(*) AS n FROM articles WHERE status = 'pending'")[0]["n"]}


@app.post("/api/review")
def review(body: ReviewIn):
    """Stores a human-verified label (for a queued story, or a correction of an auto-filed one)."""
    if not db.query("SELECT id FROM articles WHERE id = ?", (body.id,)):
        raise HTTPException(404, f"Story {body.id} does not exist.")
    db.execute("UPDATE articles SET status = 'reviewed', verified = ?, reviewed_at = ? WHERE id = ?", (body.label, db.now(), body.id))
    return {"ok": True, "pending": db.query("SELECT COUNT(*) AS n FROM articles WHERE status = 'pending'")[0]["n"]}


@app.get("/api/feedback")
def feedback():
    rows = [db.row_to_article(r) for r in db.query("SELECT * FROM articles WHERE verified IS NOT NULL ORDER BY reviewed_at DESC")]
    per_class = {c: sum(1 for r in rows if r["verified"] == i) for i, c in enumerate(CLASS_NAMES)}
    corrections = sum(1 for r in rows if r["verified"] != r["predicted"])
    stream_rows = db.query("SELECT status, predicted, gold, verified FROM articles WHERE source = 'stream' AND gold IS NOT NULL")
    auto = [r for r in stream_rows if r["status"] == "auto"]
    rev = [r for r in stream_rows if r["verified"] is not None]
    used = db.query("SELECT MAX(n_feedback) AS n FROM model_versions WHERE family = ?", (S["family"],))[0]["n"] or 0
    return {"total": len(rows), "corrections": corrections, "confirmations": len(rows) - corrections,
            "per_class": per_class, "new_since_last_retrain": max(0, len(rows) - used), "recent": rows[:12],
            "simulation": {"stream_articles": len(stream_rows), "auto_accepted": len(auto),
                           "auto_accuracy_vs_gold": (sum(r["predicted"] == r["gold"] for r in auto) / len(auto)) if auto else None,
                           "reviewed": len(rev),
                           "reviewer_agreement_with_gold": (sum(r["verified"] == r["gold"] for r in rev) / len(rev)) if rev else None}}


@app.get("/api/feedback.csv")
def feedback_csv():
    rows = db.query("SELECT id, created_at, reviewed_at, source, text, predicted, confidence, model, verified FROM articles "
                    "WHERE verified IS NOT NULL ORDER BY id")
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "created_at", "reviewed_at", "source", "text", "predicted", "confidence", "model", "verified_label"])
    for r in rows:
        w.writerow([r["id"], r["created_at"], r["reviewed_at"], r["source"], r["text"], CLASS_NAMES[r["predicted"]],
                    round(r["confidence"], 4), r["model"], CLASS_NAMES[r["verified"]]])
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=newssense_feedback.csv"})


# ------------------------------------------------------------------ retraining with feedback
def _splits():
    if S["splits"] is None:
        from newssense.data import load_splits
        S["splits"] = load_splits()
    return S["splits"]


def _retrain_svm(fb, current):
    X_train, y_train, X_val, y_val, _, _ = _splits()
    hp = M.load_json(M.result_path(M.load_json(SELECTED_PATH)["TF-IDF + SVM"]))["hyperparams"]
    X = np.concatenate([X_train, np.array([r["text"] for r in fb], dtype=object)])
    y = np.concatenate([y_train, np.array([r["verified"] for r in fb])])
    pipe = M.make_svm_pipeline(hp["ngram_range"], hp["C"]).fit(X, y)
    scores = pipe.decision_function(X_val)
    after = compute_metrics(y_val, scores.argmax(1))
    before = {"accuracy": current["val_accuracy"], "macro_f1": current["val_macro_f1"]}
    T = fit_temperature(scores, y_val)
    save = lambda path: M.save_svm(pipe, path)
    return before, after, T, save, ".joblib", f"full validation set ({len(y_val):,} stories)"


def _retrain_bert(fb, current):
    from newssense.bert import bert_logits, continue_training, load_bert
    X_train, y_train, X_val, y_val, _, _ = _splits()
    rng = np.random.default_rng(len(fb))
    # Mix the feedback with a random sample of original training stories so the model does not forget them.
    n_replay = int(min(len(X_train), max(400, 4 * len(fb))))
    idx = rng.choice(len(X_train), n_replay, replace=False)
    texts = [r["text"] for r in fb] + list(X_train[idx])
    labels = [r["verified"] for r in fb] + list(y_train[idx])
    Xv, yv = X_val[:BERT_EVAL_N], y_val[:BERT_EVAL_N]
    model, tok = load_bert(current["path"])
    before_scores = bert_logits(model, tok, Xv)
    before = compute_metrics(yv, before_scores.argmax(1))
    continue_training(model, tok, texts, labels)
    scores = bert_logits(model, tok, Xv)
    after = compute_metrics(yv, scores.argmax(1))
    T = fit_temperature(scores, yv)

    def save(path):
        model.save_pretrained(path)
        tok.save_pretrained(path)
    return before, after, T, save, "", f"{len(yv):,} validation stories (same set for both versions)"


@app.post("/api/retrain")
def retrain():
    """Retrains the deployed model with every human-verified story and compares it with the current
    version on the VALIDATION set. The new version is used only if its macro-F1 is at least as high."""
    require_model()
    if S["family"] not in ("TF-IDF + SVM", "BERT"):
        raise HTTPException(409, f"Retraining from the app is available for TF-IDF + SVM and BERT, not {S['family']}.")
    if not retrain_lock.acquire(blocking=False):
        raise HTTPException(409, "A retraining run is already in progress.")
    try:
        fb = db.query("SELECT text, verified FROM articles WHERE verified IS NOT NULL")
        if not fb:
            raise HTTPException(409, "There are no verified labels yet. Review some stories first.")
        current = db.query("SELECT * FROM model_versions WHERE family = ? AND active = 1 ORDER BY id DESC LIMIT 1", (S["family"],))[0]
        t0 = time.perf_counter()
        trainer = _retrain_bert if S["family"] == "BERT" else _retrain_svm
        before, after, T, save, ext, eval_on = trainer(fb, current)
        seconds = time.perf_counter() - t0
        promote = after["macro_f1"] >= (before["macro_f1"] or 0)
        vid = None
        if promote:
            n = db.query("SELECT COUNT(*) AS n FROM model_versions")[0]["n"] + 1
            path = MODELS_DIR / (f"bert_feedback_v{n}" if S["family"] == "BERT" else f"svm_feedback_v{n}{ext}")
            save(path)
            vid = db.execute("INSERT INTO model_versions(created_at, family, path, n_feedback, val_accuracy, val_macro_f1, temperature, active, note) "
                             "VALUES (?, ?, ?, ?, ?, ?, ?, 0, 'feedback')",
                             (db.now(), S["family"], str(path), len(fb), after["accuracy"], after["macro_f1"], T))
            activate_version(vid)
        return {"version": vid, "family": S["family"], "n_feedback": len(fb), "seconds": seconds, "promoted": promote,
                "before": before, "after": after, "evaluated_on": eval_on}
    finally:
        retrain_lock.release()


def activate_version(vid):
    v = db.query("SELECT * FROM model_versions WHERE id = ?", (vid,))[0]
    if v["family"] != S["family"]:
        raise HTTPException(409, "That version belongs to a model that is not deployed.")
    S["model"] = M.load_family(v["family"], S["model"].key, v["path"], v["temperature"] or 1.0)
    db.execute("UPDATE model_versions SET active = CASE WHEN id = ? THEN 1 ELSE 0 END WHERE family = ?", (vid, v["family"]))
    # keep disk use small: delete retrained BERT copies that are no longer in use (about 440 MB each)
    for old in db.query("SELECT * FROM model_versions WHERE family = 'BERT' AND note = 'feedback' AND active = 0"):
        if Path(old["path"]).exists() and old["id"] != vid:
            shutil.rmtree(old["path"], ignore_errors=True)
            db.execute("DELETE FROM model_versions WHERE id = ?", (old["id"],))


@app.get("/api/versions")
def versions():
    return {"items": db.query("SELECT * FROM model_versions WHERE family = ? ORDER BY id DESC", (S["family"],))}


@app.post("/api/versions/{vid}/activate")
def activate(vid: int):
    rows = db.query("SELECT * FROM model_versions WHERE id = ?", (vid,))
    if not rows or not Path(rows[0]["path"]).exists():
        raise HTTPException(404, f"Version {vid} does not exist.")
    activate_version(vid)
    return {"ok": True}


@app.post("/api/settings")
def settings(body: SettingsIn):
    if body.threshold is not None:
        db.set_setting("threshold", round(float(body.threshold), 2))
    return status()


@app.get("/api/metrics")
def metrics():
    if not S["metrics"]:
        raise HTTPException(404, "No results yet. Run  python scripts/train.py  first.")
    return S["metrics"]


@app.post("/api/reset")
def reset():
    """Deletes all stored stories and reviews (keeps trained models). Handy before a demo."""
    db.execute("DELETE FROM articles")
    return {"ok": True}
