"""Evaluation shared by the training script and the web app.

build_metrics() turns the saved validation/test scores of every model into results/metrics.json,
which is everything the Results page of the web app shows. Rules:
  * temperatures and thresholds are fitted on the VALIDATION set only;
  * the TEST set is only used to report final numbers.
"""
import json
import math

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support)

from .config import (ALL_KEYS, CLASS_NAMES, FAMILIES, METRICS_PATH, MODELS_DIR, NUM_CLASSES, RESULTS_DIR, SEED,
                     SELECTED_PATH, TARGET_ACCEPTED_ACC, TEMPERATURES_PATH, THRESHOLDS_PATH)
from .models import load_json, load_scores, result_path, softmax

LITERATURE = [  # reported by the original papers, NOT our results
    ("Zhang et al. 2015", "n-gram TF-IDF baseline", 92.36),
    ("Zhang et al. 2015", "Character-level CNN (selected setting)", 90.49),
    ("Conneau et al. 2017", "VDCNN, 29 layers", 91.33),
    ("Joulin et al. 2017", "fastText, unigrams", 91.5),
    ("Joulin et al. 2017", "fastText, bigrams", 92.5),
    ("Johnson & Zhang 2017", "DPCNN", 93.13),
    ("Howard & Ruder 2018", "ULMFiT", 94.99),
    ("Sun et al. 2019", "BERT, task-adapted setting", 95.20),
    ("Chen et al. 2020", "MixText, 10 labels per class", 88.40),
]


def compute_metrics(y, pred):
    return {"accuracy": float(accuracy_score(y, pred)), "macro_f1": float(f1_score(y, pred, average="macro"))}


def nll(probs, y):
    return float(-np.mean(np.log(probs[np.arange(len(y)), y] + 1e-12)))


def fit_temperature(val_scores, y_val):
    """Temperature scaling: the T that minimises log-loss on validation. It never changes the predicted class."""
    temps = np.exp(np.linspace(np.log(0.01), np.log(10), 300))
    return float(temps[np.argmin([nll(softmax(val_scores, T), y_val) for T in temps])])


def expected_calibration_error(probs, y, n_bins=15):
    conf, correct = probs.max(1), probs.argmax(1) == y
    edges, ece = np.linspace(0, 1, n_bins + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def reliability_bins(probs, y, n_bins=10):
    conf, correct = probs.max(1), probs.argmax(1) == y
    edges, rows = np.linspace(0, 1, n_bins + 1), []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() >= 20:
            rows.append({"confidence": float(conf[m].mean()), "accuracy": float(correct[m].mean()), "count": int(m.sum())})
    return rows


def routing_stats(probs, y, t):
    conf, pred = probs.max(1), probs.argmax(1)
    acc_mask = conf >= t
    return {"threshold": float(t), "coverage": float(acc_mask.mean()),
            "accepted_accuracy": float((pred[acc_mask] == y[acc_mask]).mean()) if acc_mask.any() else None,
            "sent_to_review": int((~acc_mask).sum()),
            "system_accuracy_with_review": float(((pred == y) & acc_mask).mean() + (~acc_mask).mean())}


def threshold_curve(probs, y):
    return [routing_stats(probs, y, t) for t in np.round(np.arange(0.25, 0.995, 0.01), 2)]


def choose_threshold(probs, y, target=TARGET_ACCEPTED_ACC):
    """Lowest threshold whose accepted accuracy on validation reaches the target (= most automation)."""
    for t in np.round(np.arange(0.50, 0.995, 0.01), 2):
        s = routing_stats(probs, y, t)
        if s["coverage"] > 0 and s["accepted_accuracy"] >= target:
            return float(t), True
    return 0.99, False


def mcnemar(y, pred_a, pred_b):
    a_ok, b_ok = pred_a == y, pred_b == y
    only_a, only_b = int(np.sum(a_ok & ~b_ok)), int(np.sum(~a_ok & b_ok))
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return only_a, only_b, float(p)


def bootstrap_ci(y, pred, n_boot=500, seed=SEED):
    rng = np.random.default_rng(seed)
    accs = [(pred[i] == y[i]).mean() for i in (rng.integers(0, len(y), len(y)) for _ in range(n_boot))]
    return [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))]


def _clean(obj):
    """JSON cannot hold NaN/inf (the browser would reject the file), so turn them into null."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if math.isnan(obj) or math.isinf(obj) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(_clean(obj), f, indent=1)


def svm_top_features(path, k=12):
    try:
        import joblib
        pipe = joblib.load(path)
        names = pipe.named_steps["tfidf"].get_feature_names_out()
        coef = pipe.named_steps["svm"].coef_
        return {CLASS_NAMES[c]: [str(names[i]) for i in np.argsort(coef[c])[::-1][:k]] for c in range(NUM_CLASSES)}
    except Exception:
        return {}


def build_metrics(y_val, y_test, log=print):
    selected = load_json(SELECTED_PATH)
    if (RESULTS_DIR / "bert.json").exists() and load_scores("bert", "val") is not None:
        selected["BERT"] = "bert"                          # e.g. BERT files copied in from Colab
        write_json(SELECTED_PATH, selected)

    models = []
    test_pred = {}
    for key in ALL_KEYS:
        r = load_json(result_path(key))
        st, sv = load_scores(key, "test"), load_scores(key, "val")
        if not r or st is None or sv is None:
            continue
        if len(st) != len(y_test) or len(sv) != len(y_val):
            log(f"Skipping {key}: its saved scores do not match the current split sizes (different data split?)")
            continue
        pred = st.argmax(1)
        test_pred[key] = pred
        p, rc, f1, _ = precision_recall_fscore_support(y_test, pred, labels=range(NUM_CLASSES), zero_division=0)
        models.append({**{k: v for k, v in r.items() if not k.startswith("quantized")},
                       "selected": selected.get(r.get("family")) == key,
                       "test_accuracy_ci95": bootstrap_ci(y_test, pred),
                       "per_class": {CLASS_NAMES[c]: {"precision": p[c], "recall": rc[c], "f1": f1[c]} for c in range(NUM_CLASSES)},
                       "confusion": confusion_matrix(y_test, pred, labels=range(NUM_CLASSES)).tolist()})

    families, temps, thresholds = {}, {}, {}
    for fam in FAMILIES:
        key = selected.get(fam)
        if key not in test_pred:
            continue
        sv, st = load_scores(key, "val"), load_scores(key, "test")
        T = fit_temperature(sv, y_val)
        pv, pt = softmax(sv, T), softmax(st, T)
        t, met = choose_threshold(pv, y_val)
        temps[fam], thresholds[fam] = T, t
        families[fam] = {"key": key, "temperature": T, "threshold": t, "target_met_on_val": met,
                         "val_macro_f1": load_json(result_path(key))["val_macro_f1"],
                         "ece_test_before": expected_calibration_error(softmax(st), y_test),
                         "ece_test_after": expected_calibration_error(pt, y_test),
                         "reliability_test": reliability_bins(pt, y_test),
                         "threshold_curve_val": threshold_curve(pv, y_val),
                         "routing_test": routing_stats(pt, y_test, t)}
    write_json(TEMPERATURES_PATH, temps)
    write_json(THRESHOLDS_PATH, thresholds)
    production = max(families, key=lambda f: families[f]["val_macro_f1"]) if families else None

    keys = list(test_pred)
    pairs = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b, p = mcnemar(y_test, test_pred[keys[i]], test_pred[keys[j]])
            pairs.append({"a": keys[i], "b": keys[j], "only_a": a, "only_b": b, "p_value": p})

    answer = None
    if "BERT" in families and len(families) > 1:
        bert = next(m for m in models if m["model_key"] == "bert")
        simple = max((m for m in models if m["model_key"] != "bert"), key=lambda m: m["val_macro_f1"])
        a, b, p = mcnemar(y_test, test_pred["bert"], test_pred[simple["model_key"]])
        answer = {"best_simple": simple["model_key"],
                  "accuracy_gain_points": 100 * (bert["test_accuracy"] - simple["test_accuracy"]),
                  "errors_removed_share": 1 - (1 - bert["test_accuracy"]) / max(1e-9, 1 - simple["test_accuracy"]),
                  "only_bert_correct": a, "only_simple_correct": b, "p_value": p,
                  "train_time_ratio": bert["train_time_s"] / max(1e-9, simple["train_time_s"]),
                  "cpu_inference_ratio": bert.get("infer_ms_per_1k_cpu", bert["infer_ms_per_1k"]) / max(1e-9, simple["infer_ms_per_1k"]),
                  "size_ratio": bert["model_size_mb"] / max(1e-9, simple["model_size_mb"])}

    metrics = {"dataset": load_json(RESULTS_DIR / "data_summary.json"), "models": models, "families": families,
               "production": production, "mcnemar": pairs, "research_answer": answer,
               "svm_top_features": svm_top_features(MODELS_DIR / f"{selected['TF-IDF + SVM']}.joblib") if "TF-IDF + SVM" in families else {},
               "bert_history": load_json(RESULTS_DIR / "bert_history.json"),
               "literature": [{"source": s, "method": m, "accuracy": a} for s, m, a in LITERATURE],
               "target_accepted_accuracy": TARGET_ACCEPTED_ACC, "class_names": CLASS_NAMES}
    write_json(METRICS_PATH, metrics)
    log(f"Wrote {METRICS_PATH}  (models: {', '.join(keys)}; production model: {production})")
    return metrics
