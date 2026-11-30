"""Plain LightGBM baseline: raw features, native categoricals, no original
data, untuned-but-sensible params. This is the number every later model and
feature idea has to beat.

Run from the project root:  python -m models.lgb_baseline
"""
import lightgbm as lgb

from src.config import BASE_FEATURES, CAT_COLS, SEED
from src.cv import run_cv
from src.data import load_data

PARAMS = {
    "objective": "binary",
    "metric": "auc",
    "learning_rate": 0.05,
    "num_leaves": 127,
    "min_child_samples": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "seed": SEED,
    "verbosity": -1,
    "n_jobs": -1,
}


def make_fit_predict(params, early_stopping=200):
    def fit_predict(X_tr, y_tr, X_va, y_va, X_te):
        cats = [c for c in CAT_COLS if c in X_tr.columns]
        dtr = lgb.Dataset(X_tr, y_tr, categorical_feature=cats)
        dva = lgb.Dataset(X_va, y_va, categorical_feature=cats, reference=dtr)
        model = lgb.train(
            params, dtr, num_boost_round=50000, valid_sets=[dva],
            callbacks=[lgb.early_stopping(early_stopping, verbose=False)],
        )
        it = model.best_iteration
        return (
            model.predict(X_va, num_iteration=it),
            model.predict(X_te, num_iteration=it),
            {"best_iter": it},
        )
    return fit_predict


fit_predict = make_fit_predict(PARAMS)


if __name__ == "__main__":
    train, test, orig = load_data()
    run_cv("lgb_baseline", fit_predict, train, test, BASE_FEATURES,
           notes="raw features, native cats, no orig")
