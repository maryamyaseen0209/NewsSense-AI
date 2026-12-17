"""Train and evaluate the NewsSense AI models, then write everything the web app needs.

Usage (from the project folder):
    python scripts/train.py                  # data + TF-IDF/SVM + fastText (+ BERT files if present) -> metrics
    python scripts/train.py --quick          # small subsets, ~1 minute, to check your setup (never report these)
    python scripts/train.py --bert           # also fine-tune BERT (needs a GPU; or use the Colab notebook)
    python scripts/train.py --finalize-only  # only rebuild calibration/thresholds/metrics (e.g. after copying BERT from Colab)

Hyperparameters are chosen on the VALIDATION set; the TEST set is only used for final numbers.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from newssense.config import DATA_DIR, MODELS_DIR, RESULTS_DIR, SELECTED_PATH, ensure_dirs  # noqa: E402
from newssense.data import build_splits, load_splits  # noqa: E402
from newssense.evaluate import build_metrics, compute_metrics, write_json  # noqa: E402
from newssense import models as M  # noqa: E402


def size_mb(path):
    path = Path(path)
    if path.is_dir():
        return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6
    return path.stat().st_size / 1e6


def record(key, family, variant, hyperparams, val_scores, test_scores, y_val, y_test, train_s, infer_s, n_test, model_path, **extra):
    M.save_scores(key, "val", val_scores)
    M.save_scores(key, "test", test_scores)
    v, t = compute_metrics(y_val, val_scores.argmax(1)), compute_metrics(y_test, test_scores.argmax(1))
    M.update_json(M.result_path(key), model_key=key, family=family, variant=variant, hyperparams=hyperparams,
                  val_accuracy=v["accuracy"], val_macro_f1=v["macro_f1"],
                  test_accuracy=t["accuracy"], test_macro_f1=t["macro_f1"],
                  train_time_s=train_s, infer_ms_per_1k=1e6 * infer_s / n_test, infer_device=extra.pop("device", "CPU"),
                  model_size_mb=size_mb(model_path), **extra)
    print(f"  {key:17s} val acc {v['accuracy']:.4f} | test acc {t['accuracy']:.4f} | test macro-F1 {t['macro_f1']:.4f} | train {train_s:.1f}s")
    return v["macro_f1"]


def train_svm(X_train, y_train, X_val, y_val, X_test, y_test, grid=True):
    print("\n[1/3] TF-IDF + Linear SVM")
    best = {}
    for ngram in [(1, 1), (1, 2)]:
        Cs = [0.1, 0.25, 0.5, 1.0] if grid else [0.5]
        vec = M.make_vectorizer(ngram)
        Xtr, Xva = vec.fit_transform(X_train), vec.transform(X_val)
        from sklearn.svm import LinearSVC
        scores = {}
        for C in Cs:
            clf = LinearSVC(C=C, dual="auto", random_state=M.SEED, max_iter=5000).fit(Xtr, y_train)
            scores[C] = compute_metrics(y_val, clf.predict(Xva))["macro_f1"]
            print(f"  grid ngram={ngram} C={C}: val macro-F1 {scores[C]:.4f}")
        best[ngram] = max(scores, key=scores.get)
    val_f1 = {}
    for ngram, C in best.items():
        key = "svm_unigram" if ngram == (1, 1) else "svm_bigram"
        pipe = M.make_svm_pipeline(ngram, C)
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        train_s = time.perf_counter() - t0
        sv = pipe.decision_function(X_val)
        t0 = time.perf_counter()
        st = pipe.decision_function(X_test)
        infer_s = time.perf_counter() - t0
        path = MODELS_DIR / f"{key}.joblib"
        M.save_svm(pipe, path)
        hp = {"ngram_range": list(ngram), "C": C, "min_df": 2, "max_df": 0.95, "sublinear_tf": True}
        val_f1[key] = record(key, "TF-IDF + SVM", f"ngram={ngram}", hp, sv, st, y_val, y_test, train_s, infer_s, len(X_test), path,
                             n_features=len(pipe.named_steps["tfidf"].vocabulary_))
    M.update_json(SELECTED_PATH, **{"TF-IDF + SVM": max(val_f1, key=val_f1.get)})


def train_ft(X_train, y_train, X_val, y_val, X_test, y_test, grid=True):
    print("\n[2/3] fastText")
    if M.fasttext is None:
        print(f"  fastText is not installed, skipping ({M.FASTTEXT_ERROR}).\n  Windows: pip install fasttext-wheel")
        return
    train_file = DATA_DIR / "fasttext_train.txt"
    M.write_ft_file(X_train, y_train, train_file)
    val_f1 = {}
    for wn in [1, 2]:
        settings = [(lr, dim) for lr in [0.1, 0.25, 0.5] for dim in [10, 50]] if grid else [(0.25, 50)]
        scores = {}
        for lr, dim in settings:
            m = M.train_fasttext(train_file, wn, lr, dim)
            scores[(lr, dim)] = compute_metrics(y_val, M.ft_predict_proba(m, X_val).argmax(1))["macro_f1"]
            print(f"  grid wordNgrams={wn} lr={lr} dim={dim}: val macro-F1 {scores[(lr, dim)]:.4f}")
        lr, dim = max(scores, key=scores.get)
        key = "fasttext_unigram" if wn == 1 else "fasttext_bigram"
        t0 = time.perf_counter()
        m = M.train_fasttext(train_file, wn, lr, dim)
        train_s = time.perf_counter() - t0
        sv = np.log(M.ft_predict_proba(m, X_val) + 1e-12)
        t0 = time.perf_counter()
        st = np.log(M.ft_predict_proba(m, X_test) + 1e-12)
        infer_s = time.perf_counter() - t0
        path = MODELS_DIR / f"{key}.bin"
        m.save_model(str(path))
        hp = {"wordNgrams": wn, "lr": lr, "dim": dim, "epoch": 5, "bucket": 2_000_000}
        val_f1[key] = record(key, "fastText", f"wordNgrams={wn}", hp, sv, st, y_val, y_test, train_s, infer_s, len(X_test), path)
    M.update_json(SELECTED_PATH, fastText=max(val_f1, key=val_f1.get))


def train_bert_model(X_train, y_train, X_val, y_val, X_test, y_test, model_name, epochs, batch_size, limit):
    print("\n[3/3] BERT")
    from newssense.bert import DEVICE, bert_logits, train_bert
    if DEVICE.type != "cuda":
        print("  Warning: no GPU found. Fine-tuning BERT on a CPU takes many hours; use the Colab notebook instead.")
    if limit:
        X_train, y_train = X_train[:limit], y_train[:limit]
    model, tok, history, train_s = train_bert(model_name, X_train, y_train, X_val, y_val, epochs=epochs, batch_size=batch_size)
    path = MODELS_DIR / "bert"
    model.save_pretrained(path)
    tok.save_pretrained(path)
    write_json(RESULTS_DIR / "bert_history.json", history)
    sv = bert_logits(model, tok, X_val)
    t0 = time.perf_counter()
    st = bert_logits(model, tok, X_test)
    infer_s = time.perf_counter() - t0
    model.to("cpu")
    t0 = time.perf_counter()
    bert_logits(model, tok, X_test[:256], batch_size=32)
    cpu_ms_per_1k = 1e6 * (time.perf_counter() - t0) / 256
    hp = {"model": model_name, "max_len": 128, "epochs": epochs, "batch_size": batch_size, "lr": 2e-5, "warmup": 0.06}
    record("bert", "BERT", model_name, hp, sv, st, y_val, y_test, train_s, infer_s, len(X_test), path,
           device="GPU" if DEVICE.type == "cuda" else "CPU", infer_ms_per_1k_cpu=cpu_ms_per_1k,
           n_parameters=int(sum(p.numel() for p in model.parameters())))
    M.update_json(SELECTED_PATH, BERT="bert")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="small subsets for a fast setup check")
    ap.add_argument("--no-grid", action="store_true", help="skip hyperparameter search (use known-good settings)")
    ap.add_argument("--skip-svm", action="store_true")
    ap.add_argument("--skip-fasttext", action="store_true")
    ap.add_argument("--bert", action="store_true", help="fine-tune BERT here (GPU strongly recommended)")
    ap.add_argument("--bert-model", default="bert-base-uncased", help="or distilbert-base-uncased")
    ap.add_argument("--bert-epochs", type=int, default=2)
    ap.add_argument("--bert-batch", type=int, default=32)
    ap.add_argument("--bert-limit", type=int, default=0, help="train BERT on only the first N articles")
    ap.add_argument("--finalize-only", action="store_true", help="skip training; rebuild calibration and metrics")
    args = ap.parse_args()
    ensure_dirs()

    if not args.finalize_only:
        print("[0/3] Data: cleaning, removing duplicates/leakage, fixed stratified split")
        *_, summary = build_splits(quick=args.quick)
        write_json(RESULTS_DIR / "data_summary.json", summary)
        print(f"  train {summary['train']:,} | validation {summary['val']:,} | test {summary['test']:,} | "
              f"removed: {summary['removed_conflicting']} conflicting, {summary['removed_duplicates']} duplicates, "
              f"{summary['removed_test_overlap']} also in test")
    X_train, y_train, X_val, y_val, X_test, y_test = load_splits()

    if not args.finalize_only:
        grid = not (args.no_grid or args.quick)
        if not args.skip_svm:
            train_svm(X_train, y_train, X_val, y_val, X_test, y_test, grid)
        if not args.skip_fasttext:
            train_ft(X_train, y_train, X_val, y_val, X_test, y_test, grid)
        if args.bert:
            train_bert_model(X_train, y_train, X_val, y_val, X_test, y_test, args.bert_model,
                             1 if args.quick else args.bert_epochs, args.bert_batch, args.bert_limit or (2000 if args.quick else 0))

    print("\nCalibration, thresholds and comparison (validation for choices, test for reporting)")
    build_metrics(y_val, y_test)
    print("\nDone. Start the web app with:  python -m uvicorn app.main:app --port 8000")


if __name__ == "__main__":
    main()
