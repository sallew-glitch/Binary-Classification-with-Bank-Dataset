"""Shared cross-validation runner.

Every model is a `fit_predict` function:

    fit_predict(X_tr, y_tr, X_va, y_va, X_te) -> (va_pred, te_pred, info)

where `info` is a dict of anything worth logging (e.g. best iteration).
`run_cv` handles folds, optional original-data augmentation, scoring and
saving OOF / test predictions so the stacker can pick them up later.
"""
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import ID, OOF_DIR, RESULTS_PATH, SUB_DIR, TARGET, TEST_DIR
from src.data import get_folds


def run_cv(name, fit_predict, train, test, features, orig=None, notes=""):
    """Run K-fold CV for one model.

    orig: if given, the original dataset is appended to every training fold
          (never to validation), so CV stays measured on competition data only.
    """
    for d in (OOF_DIR, TEST_DIR, SUB_DIR):
        d.mkdir(parents=True, exist_ok=True)

    folds = get_folds(train)
    y = train[TARGET].values
    X, X_te = train[features], test[features]

    oof = np.zeros(len(train))
    te_pred = np.zeros(len(test))
    fold_scores, infos = [], []
    t0 = time.time()

    for k in np.unique(folds):
        tr_idx, va_idx = np.where(folds != k)[0], np.where(folds == k)[0]
        X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
        if orig is not None:
            X_tr = pd.concat([X_tr, orig[features]], ignore_index=True)
            y_tr = np.concatenate([y_tr, orig[TARGET].values])

        t_fold = time.time()
        va_pred, te_fold, info = fit_predict(X_tr, y_tr, X.iloc[va_idx], y[va_idx], X_te)
        oof[va_idx] = va_pred
        te_pred += te_fold / len(np.unique(folds))

        score = roc_auc_score(y[va_idx], va_pred)
        fold_scores.append(score)
        infos.append(info)
        print(f"[{name}] fold {k}: AUC {score:.6f}  ({time.time() - t_fold:.0f}s)  {info}", flush=True)

    cv = roc_auc_score(y, oof)
    elapsed = time.time() - t0
    print(f"[{name}] CV AUC {cv:.6f}  (fold mean {np.mean(fold_scores):.6f} "
          f"+/- {np.std(fold_scores):.6f})  total {elapsed:.0f}s", flush=True)

    np.save(OOF_DIR / f"{name}.npy", oof)
    np.save(TEST_DIR / f"{name}.npy", te_pred)
    pd.DataFrame({ID: test[ID], TARGET: te_pred}).to_csv(SUB_DIR / f"{name}.csv", index=False)

    row = pd.DataFrame([{
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "name": name,
        "cv_auc": round(cv, 6),
        "fold_mean": round(float(np.mean(fold_scores)), 6),
        "fold_std": round(float(np.std(fold_scores)), 6),
        # wrappers that add per-fold columns (e.g. target encoding) report the true count
        "n_features": infos[0].get("n_features", len(features)),
        "use_orig": orig is not None,
        "seconds": round(elapsed),
        "notes": notes,
        "info": json.dumps(infos, default=str),
    }])
    row.to_csv(RESULTS_PATH, mode="a", header=not RESULTS_PATH.exists(), index=False)
    return cv, oof, te_pred
