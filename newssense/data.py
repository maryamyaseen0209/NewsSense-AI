"""Loading AG News, removing duplicates/leakage, and making the fixed train/validation/test split.

Same steps and same random seed as the notebook (Sections 1-2), so the splits are identical.
"""
import shutil

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DATA_DIR, SEED, VAL_SIZE, CLASS_NAMES
from .text import build_text, normalize


def find_raw_files():
    train_path, test_path = DATA_DIR / "train.csv", DATA_DIR / "test.csv"
    if train_path.exists() and test_path.exists():
        return train_path, test_path
    try:
        import kagglehub
        path = kagglehub.dataset_download("amananandrai/ag-news-classification-dataset")
        shutil.copy(f"{path}/train.csv", train_path)
        shutil.copy(f"{path}/test.csv", test_path)
        print("Downloaded AG News from Kaggle into", DATA_DIR)
        return train_path, test_path
    except Exception as e:
        raise SystemExit(
            f"\nCould not find or download AG News ({e}).\n"
            f"Download it from https://www.kaggle.com/datasets/amananandrai/ag-news-classification-dataset\n"
            f"and put train.csv and test.csv in: {DATA_DIR}\n")


def read_agnews_csv(path):
    """Reads Kaggle's CSV (header 'Class Index,Title,Description') or the original header-less one."""
    df = pd.read_csv(path, header=None, dtype=str)
    if str(df.iloc[0, 0]).strip().lower().startswith("class"):
        df = df.iloc[1:]
    df = df.iloc[:, :3]
    df.columns = ["label", "title", "description"]
    df["label"] = df["label"].astype(int)
    return df.reset_index(drop=True)


def prepare(df):
    out = pd.DataFrame({"text": [build_text(t, d) for t, d in zip(df["title"], df["description"])],
                        "label": df["label"].values - 1})            # labels 1..4 -> 0..3
    out["norm"] = out["text"].map(normalize)
    return out


def build_splits(quick=False):
    """Returns (train_df, val_df, test_df, summary) and saves the splits as CSV files."""
    train_path, test_path = find_raw_files()
    train_raw, test_raw = read_agnews_csv(train_path), read_agnews_csv(test_path)
    train_all, test_df = prepare(train_raw), prepare(test_raw)

    # Leakage / noise checks: remove from TRAIN only, never touch the official test set
    label_counts = train_all.groupby("norm")["label"].nunique()
    conflicting = set(label_counts[label_counts > 1].index)
    m_conflict = train_all["norm"].isin(conflicting)
    m_dup = train_all.duplicated("norm", keep="first") & ~m_conflict
    m_overlap = train_all["norm"].isin(set(test_df["norm"])) & ~m_conflict & ~m_dup
    train_all = train_all[~(m_conflict | m_dup | m_overlap)].reset_index(drop=True)

    train_df, val_df = train_test_split(train_all, test_size=VAL_SIZE, stratify=train_all["label"], random_state=SEED)
    if quick:
        train_df = train_df.groupby("label", group_keys=False).sample(n=2500, random_state=SEED)
        val_df = val_df.groupby("label", group_keys=False).sample(n=300, random_state=SEED)
        test_df = test_df.groupby("label", group_keys=False).sample(n=300, random_state=SEED)
    train_df, val_df, test_df = (d.reset_index(drop=True) for d in (train_df, val_df, test_df))
    for name, d in [("train_split", train_df), ("val_split", val_df), ("test_clean", test_df)]:
        d[["text", "label"]].to_csv(DATA_DIR / f"{name}.csv", index=False)

    lengths = (train_raw["title"].fillna("") + " " + train_raw["description"].fillna("")).str.split().str.len()
    summary = {"raw_train": len(train_raw), "raw_test": len(test_raw),
               "removed_conflicting": int(m_conflict.sum()), "removed_duplicates": int(m_dup.sum()),
               "removed_test_overlap": int(m_overlap.sum()),
               "train": len(train_df), "val": len(val_df), "test": len(test_df),
               "median_words": float(lengths.median()),
               "class_counts_raw_train": {c: int((train_raw["label"] == i + 1).sum()) for i, c in enumerate(CLASS_NAMES)},
               "quick_run": bool(quick)}
    return train_df, val_df, test_df, summary


def load_splits():
    """Loads the saved splits as numpy arrays: (X_train, y_train, X_val, y_val, X_test, y_test)."""
    out = []
    for name in ["train_split", "val_split", "test_clean"]:
        path = DATA_DIR / f"{name}.csv"
        if not path.exists():
            raise SystemExit(f"{path} is missing. Run:  python scripts/train.py")
        d = pd.read_csv(path, keep_default_na=False)
        out += [d["text"].to_numpy(dtype=object), d["label"].to_numpy().astype(int)]
    return tuple(out)
