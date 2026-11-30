"""Level-2 stacking on saved out-of-fold predictions.

Each base model's OOF predictions (train) and fold-averaged test predictions
become the meta-model's features, on the logit scale. The meta-model is
evaluated with run_cv on the same folds, so its CV is directly comparable to
the base models'.

Run from the project root:
    python -m models.stack                                   # default base models
    python -m models.stack lgb_tuned xgb_fe cat_fe           # choose base models
    python -m models.stack --raw                             # LightGBM meta + raw columns
    python -m models.stack lgb_pairs xgb_pairs --name my_stack   # explicit output name
"""
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from models.lgb_baseline import PARAMS, make_fit_predict
from src.config import BASE_FEATURES, ID, OOF_DIR, TARGET, TEST_DIR
from src.cv import run_cv
from src.data import load_data

DEFAULT_BASES = ["lgb_tuned", "xgb_fe", "cat_fe"]


def _logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def stack_frames(bases, with_raw=False):
    train, test, _ = load_data()
    keep_tr = [ID, TARGET] + (BASE_FEATURES if with_raw else [])
    keep_te = [ID] + (BASE_FEATURES if with_raw else [])
    tr, te = train[keep_tr].copy(), test[keep_te].copy()
    for b in bases:
        tr[b] = _logit(np.load(OOF_DIR / f"{b}.npy"))
        te[b] = _logit(np.load(TEST_DIR / f"{b}.npy"))
    return tr, te


def lr_fit_predict(X_tr, y_tr, X_va, y_va, X_te):
    model = LogisticRegression(C=1.0, max_iter=1000)
    model.fit(X_tr, y_tr)
    weights = {c: round(float(w), 4) for c, w in zip(X_tr.columns, model.coef_[0])}
    return model.predict_proba(X_va)[:, 1], model.predict_proba(X_te)[:, 1], {"weights": weights}


# Small, heavily regularised LightGBM meta-model that also sees the raw columns,
# so it can learn where each base model is more reliable.
LGB_META_PARAMS = {
    **PARAMS, "learning_rate": 0.02, "num_leaves": 15, "min_child_samples": 500,
    "feature_fraction": 0.7, "lambda_l2": 10.0,
}


if __name__ == "__main__":
    args = sys.argv[1:]
    with_raw = "--raw" in args
    name = None
    if "--name" in args:  # explicit output name, so different base sets never overwrite each other
        i = args.index("--name")
        name = args[i + 1]
        del args[i:i + 2]
    bases = [a for a in args if a != "--raw"] or DEFAULT_BASES
    tr, te = stack_frames(bases, with_raw=with_raw)
    if with_raw:
        run_cv(name or f"stack_lgb_raw_{len(bases)}", make_fit_predict(LGB_META_PARAMS, early_stopping=300),
               tr, te, bases + BASE_FEATURES,
               notes="LightGBM meta on base-model logits + 16 raw columns: " + ", ".join(bases))
    else:
        run_cv(name or f"stack_lr_{len(bases)}", lr_fit_predict, tr, te, bases,
               notes="logistic regression on base-model logits: " + ", ".join(bases))
