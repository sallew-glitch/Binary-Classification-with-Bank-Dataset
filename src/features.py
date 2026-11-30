"""Feature groups. Each one is either computed once on the full frames
(no target leakage possible) or applied per fold inside CV (target encoding).

- orig_stats: per value of each column, the target rate and row count in the
  ORIGINAL dataset. Uses no competition labels, so it is safe to compute once.
- freq: how often each value occurs across competition train+test. Unsupervised.
- target encoding: per-fold, cross-fitted encoding on competition labels.
  Must run inside CV -> see `with_target_encoding`.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import TargetEncoder

from src.config import BASE_FEATURES, NUM_COLS, SEED, TARGET


def _map(df, col, mapping):
    """Map a (possibly categorical) column through a dict, returning floats."""
    return pd.Series(df[col].to_numpy(), index=df.index).map(mapping).astype(float)


def add_orig_stats(train, test, orig, cols=BASE_FEATURES):
    names = []
    for c in cols:
        g = orig.groupby(c, observed=True)[TARGET].agg(["mean", "size"])
        mean_map, cnt_map = g["mean"].to_dict(), g["size"].to_dict()
        for df in (train, test):
            df[f"orig_mean_{c}"] = _map(df, c, mean_map)             # NaN if unseen in orig
            df[f"orig_cnt_{c}"] = _map(df, c, cnt_map).fillna(0.0)
        names += [f"orig_mean_{c}", f"orig_cnt_{c}"]
    return names


def add_freq(train, test, cols=NUM_COLS):
    names = []
    for c in cols:
        vc = pd.concat([train[c], test[c]]).value_counts().to_dict()
        for df in (train, test):
            df[f"freq_{c}"] = _map(df, c, vc)
        names.append(f"freq_{c}")
    return names


def _raw_codes(X, cols):
    """Integer representation of each column so TargetEncoder treats every
    distinct value (including numeric ones) as its own category."""
    out = []
    for c in cols:
        s = X[c]
        out.append(s.cat.codes.to_numpy() if isinstance(s.dtype, pd.CategoricalDtype) else s.to_numpy())
    return np.column_stack(out)


def add_pair_keys(train, test, cols=BASE_FEATURES):
    """One integer key column per pair of columns (e.g. month x day), for target
    encoding. Built on train+test values only (no labels), so it is leak-free.
    The keys themselves are not meant as model inputs: pass them as `drop` to
    `with_target_encoding` so only their encodings reach the model."""
    codes = {}
    for c in cols:
        both = pd.concat([train[c], test[c]], ignore_index=True)
        k, uniques = pd.factorize(both.astype(object) if isinstance(both.dtype, pd.CategoricalDtype) else both)
        codes[c] = (k.astype(np.int64), len(uniques))
    n_tr = len(train)
    keys = {}
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            ka, _ = codes[a]
            kb, nb = codes[b]
            keys[f"pair_{a}__{b}"] = ka * nb + kb
    names = list(keys)
    # add all columns in one operation (adding 120 one by one fragments the frame)
    train[names] = pd.DataFrame({k: v[:n_tr] for k, v in keys.items()}, index=train.index)
    test[names] = pd.DataFrame({k: v[n_tr:] for k, v in keys.items()}, index=test.index)
    return names


def with_target_encoding(fit_predict, cols=BASE_FEATURES, drop=()):
    """Wrap a fit_predict so each fold gets target-encoded copies of `cols`.

    Training rows are encoded with an inner 5-fold cross-fit (sklearn's
    TargetEncoder.fit_transform), so no row sees its own label. Validation
    and test rows are encoded with the encoder fitted on the whole training fold.
    Columns in `drop` are removed after encoding (e.g. raw pair keys).
    """
    names = [f"te_{c}" for c in cols]
    drop = list(drop)

    def wrapped(X_tr, y_tr, X_va, y_va, X_te):
        inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        enc = TargetEncoder(target_type="binary", cv=inner_cv)
        tr_enc = enc.fit_transform(_raw_codes(X_tr, cols), y_tr)
        va_enc = enc.transform(_raw_codes(X_va, cols))
        te_enc = enc.transform(_raw_codes(X_te, cols))
        def attach(X, enc_values):
            enc_df = pd.DataFrame(enc_values, columns=names, index=X.index)
            return pd.concat([X.drop(columns=drop), enc_df], axis=1)

        X_tr, X_va, X_te = attach(X_tr, tr_enc), attach(X_va, va_enc), attach(X_te, te_enc)
        va_pred, te_pred, info = fit_predict(X_tr, y_tr, X_va, y_va, X_te)
        return va_pred, te_pred, {**info, "n_features": X_tr.shape[1]}

    return wrapped
