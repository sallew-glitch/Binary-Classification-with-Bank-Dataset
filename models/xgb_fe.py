"""XGBoost on the best feature set (orig stats + freq + per-fold target encoding),
same folds as the LightGBM runs so the OOF predictions can be stacked.

Run from the project root:  python -m models.xgb_fe
"""
import xgboost as xgb

from models.lgb_tune import build
from src.config import SEED
from src.cv import run_cv
from src.data import load_data
from src.features import with_target_encoding

PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "tree_method": "hist",
    "learning_rate": 0.02,
    "max_depth": 8,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.6,
    "reg_lambda": 1.0,
    "max_cat_to_onehot": 1,   # use partition-based splits for categoricals
    "max_bin": 256,
    "seed": SEED,
    "nthread": -1,
}


def make_fit_predict(params, early_stopping=300):
    def fit_predict(X_tr, y_tr, X_va, y_va, X_te):
        dtr = xgb.DMatrix(X_tr, y_tr, enable_categorical=True)
        dva = xgb.DMatrix(X_va, y_va, enable_categorical=True)
        dte = xgb.DMatrix(X_te, enable_categorical=True)
        model = xgb.train(params, dtr, num_boost_round=50000, evals=[(dva, "valid")],
                          early_stopping_rounds=early_stopping, verbose_eval=False)
        rng = (0, model.best_iteration + 1)
        return (
            model.predict(dva, iteration_range=rng),
            model.predict(dte, iteration_range=rng),
            {"best_iter": model.best_iteration},
        )
    return fit_predict


if __name__ == "__main__":
    train, test, feats = build(*load_data())
    run_cv("xgb_fe", with_target_encoding(make_fit_predict(PARAMS)), train, test, feats,
           notes="best FE set, XGBoost untuned, lr 0.02")
