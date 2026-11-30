"""CatBoost on the best feature set (orig stats + freq + per-fold target encoding),
same folds as the other models so the OOF predictions can be stacked.
The 9 categorical columns use CatBoost's own ordered target statistics.

Run from the project root:  python -m models.cat_fe
"""
import sys

from catboost import CatBoostClassifier, Pool

from models.lgb_tune import build
from src.config import CAT_COLS, SEED
from src.cv import run_cv
from src.data import load_data
from src.features import with_target_encoding

PARAMS = {
    "loss_function": "Logloss",
    "eval_metric": "AUC",
    "iterations": 50000,
    "learning_rate": 0.05,
    "depth": 7,
    "l2_leaf_reg": 3.0,
    "border_count": 254,
    "random_seed": SEED,
    "thread_count": -1,
    "od_type": "Iter",
    "od_wait": 300,
    "use_best_model": True,
    "allow_writing_files": False,
    "verbose": 0,
}


def _pool(X, y=None):
    X = X.copy()
    cats = [c for c in CAT_COLS if c in X.columns]
    for c in cats:                       # CatBoost wants int/str categories
        X[c] = X[c].cat.codes
    return Pool(X, y, cat_features=cats)


def make_fit_predict(params):
    def fit_predict(X_tr, y_tr, X_va, y_va, X_te):
        model = CatBoostClassifier(**params)
        pva = _pool(X_va, y_va)
        model.fit(_pool(X_tr, y_tr), eval_set=pva)
        return (
            model.predict_proba(pva)[:, 1],
            model.predict_proba(_pool(X_te))[:, 1],
            {"best_iter": model.get_best_iteration()},
        )
    return fit_predict


if __name__ == "__main__":
    lr = float(sys.argv[1]) if len(sys.argv) > 1 else PARAMS["learning_rate"]
    train, test, feats = build(*load_data())
    run_cv("cat_fe", with_target_encoding(make_fit_predict({**PARAMS, "learning_rate": lr})),
           train, test, feats, notes=f"best FE set, CatBoost untuned, lr {lr}")
