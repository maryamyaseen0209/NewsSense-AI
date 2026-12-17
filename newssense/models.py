"""The three model families behind one common interface: predict_proba(texts) -> (n, 4) probabilities.

Raw scores:  SVM -> decision_function scores, fastText -> log-probabilities, BERT -> logits.
Each family's scores are divided by a temperature fitted on the validation set and passed through
softmax, so all three give calibrated probabilities that can be compared and thresholded.
"""
import json
import time

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .config import (MODELS_DIR, RESULTS_DIR, SEED, NUM_CLASSES, SELECTED_PATH, TEMPERATURES_PATH)
from .text import ft_tokenize

try:
    import fasttext
    FASTTEXT_ERROR = None
except Exception as e:          # e.g. not installed on Windows; the app still runs without it
    fasttext, FASTTEXT_ERROR = None, str(e)


def softmax(scores, T=1.0):
    z = np.asarray(scores, dtype=np.float64) / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def load_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {} if default is None else default


def update_json(path, **items):
    data = load_json(path)
    data.update(items)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    return data


# ---------------------------------------------------------------- Model 1: TF-IDF + linear SVM
def make_vectorizer(ngram_range):
    return TfidfVectorizer(lowercase=True, strip_accents="unicode", ngram_range=tuple(ngram_range),
                           min_df=2, max_df=0.95, sublinear_tf=True)


def make_svm_pipeline(ngram_range, C):
    return Pipeline([("tfidf", make_vectorizer(ngram_range)),
                     ("svm", LinearSVC(C=C, dual="auto", random_state=SEED, max_iter=5000))])


def save_svm(pipe, path):
    vec = pipe.named_steps["tfidf"]
    if hasattr(vec, "stop_words_"):
        vec.stop_words_ = None          # only lists the dropped words; removing it shrinks the file a lot
    joblib.dump(pipe, path)


# ---------------------------------------------------------------- Model 2: fastText
# fastText 0.9.3 initialises its embedding matrix in 10 blocks, one per thread. With fewer than 10 threads
# part of the matrix stays zero and training crashed with "Encountered NaN" in our tests, so use >= 10.
FT_THREADS = 10


def write_ft_file(texts, labels, path):
    with open(path, "w", encoding="utf-8") as f:
        for t, y in zip(texts, labels):
            f.write(f"__label__{y} {ft_tokenize(t)}\n")


def train_fasttext(input_file, wordNgrams, lr, dim, epoch=5):
    if fasttext is None:
        raise RuntimeError(f"fastText is not installed ({FASTTEXT_ERROR})")
    return fasttext.train_supervised(input=str(input_file), lr=lr, dim=dim, epoch=epoch, wordNgrams=wordNgrams,
                                     minCount=1, loss="softmax", bucket=2_000_000, seed=SEED,
                                     thread=FT_THREADS, verbose=0)


def ft_predict_proba(model, texts):
    """Probabilities for all 4 classes in our class order. Calls the C++ backend directly,
    which avoids fastText's predict() bug with NumPy 2."""
    toks = [ft_tokenize(t) for t in texts]
    labels, probs = model.f.multilinePredict(toks, NUM_CLASSES, 0.0, "strict")
    P = np.zeros((len(texts), NUM_CLASSES))
    for i, (ls, ps) in enumerate(zip(labels, probs)):
        for l, p in zip(ls, ps):
            P[i, int(l.replace("__label__", ""))] = p
    return P


# ---------------------------------------------------------------- common interface
class Predictor:
    def __init__(self, family, key, score_fn, temperature=1.0, note=""):
        self.family, self.key, self.score_fn = family, key, score_fn
        self.temperature, self.note = temperature, note

    def raw_scores(self, texts):
        return np.asarray(self.score_fn(list(texts)))

    def predict_proba(self, texts):
        return softmax(self.raw_scores(texts), self.temperature)

    def timed_proba(self, texts):
        t0 = time.perf_counter()
        p = self.predict_proba(texts)
        return p, (time.perf_counter() - t0) * 1000


def svm_predictor(path, key, T=1.0, family="TF-IDF + SVM"):
    pipe = joblib.load(path)
    pred = Predictor(family, key, pipe.decision_function, T)
    pred.pipe = pipe                    # kept so the TF-IDF vocabulary can be reused for keywords
    return pred


def fasttext_predictor(path, key, T=1.0):
    if fasttext is None:
        raise RuntimeError(f"fastText is not installed ({FASTTEXT_ERROR})")
    m = fasttext.load_model(str(path))
    return Predictor("fastText", key, lambda texts: np.log(ft_predict_proba(m, texts) + 1e-12), T)


def bert_predictor(path, key="bert", T=1.0):
    from .bert import load_bert, bert_logits
    model, tokenizer = load_bert(path)
    return Predictor("BERT", key, lambda texts: bert_logits(model, tokenizer, texts), T)


def load_family(family, key, path=None, T=1.0):
    """Loads one trained model family as a Predictor. `path` overrides the default file (e.g. a retrained version)."""
    if family == "TF-IDF + SVM":
        return svm_predictor(path or MODELS_DIR / f"{key}.joblib", key, T)
    if family == "fastText":
        return fasttext_predictor(path or MODELS_DIR / f"{key}.bin", key, T)
    if family == "BERT":
        return bert_predictor(path or MODELS_DIR / "bert", key, T)
    raise ValueError(f"Unknown model family {family}")


def load_tfidf_vectorizer():
    """The TF-IDF vocabulary learned by the SVM, reused for keyword extraction (not for classification)."""
    key = load_json(SELECTED_PATH).get("TF-IDF + SVM")
    path = MODELS_DIR / f"{key}.joblib" if key else None
    if path is None or not path.exists():
        return None
    return joblib.load(path).named_steps["tfidf"]


def result_path(key):
    return RESULTS_DIR / f"{key}.json"


def save_scores(key, split, scores):
    np.save(RESULTS_DIR / f"{key}_{split}_scores.npy", np.asarray(scores, dtype=np.float32))


def load_scores(key, split):
    path = RESULTS_DIR / f"{key}_{split}_scores.npy"
    return np.load(path) if path.exists() else None
