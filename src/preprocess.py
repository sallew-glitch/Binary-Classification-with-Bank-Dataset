"""Turn the engineered feature frame into scaled numeric matrices for models
that need them (logistic regression, neural nets). Everything is fitted on the
training fold only and applied to validation/test.

- probability-like columns (te_*, orig_mean_*): logit, missing -> training prior
- count columns (orig_cnt_*, freq_*): log1p
- raw numeric columns: sign(x) * log1p(|x|)  (balance can be negative)
- all of the above standardised; categorical columns one-hot encoded
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CAT_COLS, NUM_COLS

PROB_PREFIXES = ("te_", "orig_mean_")
COUNT_PREFIXES = ("orig_cnt_", "freq_")


def _logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def _numeric_block(X, cols, prior):
    out = np.empty((len(X), len(cols)), dtype=np.float64)
    for j, c in enumerate(cols):
        v = X[c].to_numpy(dtype=np.float64)
        if c.startswith(PROB_PREFIXES):
            v = _logit(np.where(np.isnan(v), prior, v))
        elif c.startswith(COUNT_PREFIXES):
            v = np.log1p(np.nan_to_num(v, nan=0.0))
        elif c in NUM_COLS:
            v = np.sign(v) * np.log1p(np.abs(v))
        out[:, j] = v
    return out


def _cat_codes(X, cats):
    return np.column_stack([X[c].cat.codes.to_numpy() for c in cats])


def dense_matrices(X_tr, y_tr, X_va, X_te):
    """Return (A_tr, A_va, A_te, column_names) as float32 arrays."""
    cats = [c for c in CAT_COLS if c in X_tr.columns]
    nums = [c for c in X_tr.columns if c not in cats]
    prior = float(np.mean(y_tr))

    scaler = StandardScaler().fit(_numeric_block(X_tr, nums, prior))
    onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(_cat_codes(X_tr, cats))

    def build(X):
        return np.hstack([
            scaler.transform(_numeric_block(X, nums, prior)),
            onehot.transform(_cat_codes(X, cats)),
        ]).astype(np.float32)

    names = nums + [f"{c}={v}" for c, vals in zip(cats, onehot.categories_) for v in vals]
    return build(X_tr), build(X_va), build(X_te), names


def value_vocab(train_col, min_count=5):
    """Map each value seen at least `min_count` times in the training fold to an
    index >= 1; everything else (rare or unseen) maps to 0."""
    vc = pd.Series(train_col).value_counts()
    keep = vc[vc >= min_count].index
    return {v: i + 1 for i, v in enumerate(keep)}


def encode_with_vocab(col, vocab):
    return pd.Series(col).map(vocab).fillna(0).astype(np.int64).to_numpy()
