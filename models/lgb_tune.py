"""LightGBM tuning on the best feature set (orig stats + freq + target encoding).

Stages (run from the project root):
    python -m models.lgb_tune lr        # baseline params, learning rate 0.05 -> 0.02, full 5-fold CV
    python -m models.lgb_tune search    # Optuna search on fold 0 only, lr 0.05 (fast proxy)
    python -m models.lgb_tune final     # best params at lr 0.02, full 5-fold CV
    python -m models.lgb_tune           # all three in order

The search uses a single holdout fold (fold 0) so each trial costs ~1 fold
instead of 5. Fold 0 is also part of the final CV, so the final CV is very
slightly optimistic; the other four folds are untouched by the search.
The Optuna study is stored in SQLite, so an interrupted search resumes.
"""
import json
import sys

import lightgbm as lgb
import numpy as np
import optuna
from sklearn.metrics import roc_auc_score

from models.lgb_baseline import PARAMS, make_fit_predict
from src.config import ARTIFACTS_DIR, BASE_FEATURES, CAT_COLS, ROOT, SEED, TARGET
from src.cv import run_cv
from src.data import get_folds, load_data
from src.features import add_freq, add_orig_stats, with_target_encoding

PARAMS_DIR = ROOT / "models" / "params"
BEST_PATH = PARAMS_DIR / "lgb_tuned.json"
STUDY_DB = ARTIFACTS_DIR / "optuna_lgb.db"
SEARCH_LR = 0.05
FINAL_LR = 0.02
N_TRIALS = 40
TIMEOUT_S = 60 * 60


def build(train, test, orig):
    train, test = train.copy(), test.copy()
    feats = list(BASE_FEATURES) + add_orig_stats(train, test, orig) + add_freq(train, test)
    return train, test, feats


def stage_lr(train, test, feats):
    params = {**PARAMS, "learning_rate": FINAL_LR}
    run_cv("lgb_fe_lr02", with_target_encoding(make_fit_predict(params, early_stopping=300)),
           train, test, feats, notes="best FE set, baseline params, lr 0.02")


def holdout_matrices(train, test, feats, fold=0):
    """Fold-0 train/valid matrices with target encoding applied exactly as in CV."""
    folds = get_folds(train)
    y = train[TARGET].values
    tr, va = np.where(folds != fold)[0], np.where(folds == fold)[0]
    out = {}

    def capture(X_tr, y_tr, X_va, y_va, X_te):
        out.update(X_tr=X_tr, y_tr=y_tr, X_va=X_va, y_va=y_va)
        return np.zeros(len(X_va)), np.zeros(len(X_te)), {}

    X = train[feats]
    with_target_encoding(capture)(X.iloc[tr], y[tr], X.iloc[va], y[va], test[feats].iloc[:10])
    return out


def stage_search(train, test, feats):
    d = holdout_matrices(train, test, feats)
    cats = [c for c in CAT_COLS if c in d["X_tr"].columns]
    # Bin the data once and reuse across trials; feature_pre_filter=False lets
    # min_child_samples vary per trial without rebuilding the Dataset.
    ds_params = {"feature_pre_filter": False, "verbosity": -1}
    dtr = lgb.Dataset(d["X_tr"], d["y_tr"], categorical_feature=cats, params=ds_params, free_raw_data=False)
    dva = lgb.Dataset(d["X_va"], d["y_va"], categorical_feature=cats, reference=dtr,
                      params=ds_params, free_raw_data=False)

    def objective(trial):
        params = {
            **PARAMS,
            "learning_rate": SEARCH_LR,
            "num_leaves": trial.suggest_int("num_leaves", 31, 1024, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 500, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.2, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "lambda_l1": trial.suggest_float("lambda_l1", 1e-3, 10.0, log=True),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 100.0, log=True),
            "min_gain_to_split": trial.suggest_float("min_gain_to_split", 0.0, 0.5),
            "cat_smooth": trial.suggest_float("cat_smooth", 1.0, 100.0, log=True),
            "cat_l2": trial.suggest_float("cat_l2", 1.0, 100.0, log=True),
        }
        model = lgb.train(params, dtr, num_boost_round=20000, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(150, verbose=False)])
        trial.set_user_attr("best_iter", model.best_iteration)
        return roc_auc_score(d["y_va"], model.predict(d["X_va"], num_iteration=model.best_iteration))

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        study_name="lgb_fe", direction="maximize", load_if_exists=True,
        storage=f"sqlite:///{STUDY_DB.as_posix()}",
        sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=10),
    )
    if len(study.trials) == 0:  # trial 0 = current baseline params, as the reference point
        study.enqueue_trial({
            "num_leaves": 127, "min_child_samples": 50, "feature_fraction": 0.8,
            "bagging_fraction": 0.8, "lambda_l1": 1e-3, "lambda_l2": 1.0,
            "min_gain_to_split": 0.0, "cat_smooth": 10.0, "cat_l2": 10.0,
        })

    def report(study, trial):
        print(f"trial {trial.number:3d}: AUC {trial.value:.6f}  iters {trial.user_attrs.get('best_iter')}  "
              f"best so far {study.best_value:.6f} (#{study.best_trial.number})", flush=True)

    # count only finished trials: a queued (WAITING) trial still needs to run
    done = sum(t.state.is_finished() for t in study.trials)
    remaining = max(0, N_TRIALS - done)
    study.optimize(objective, n_trials=remaining, timeout=TIMEOUT_S, callbacks=[report])

    PARAMS_DIR.mkdir(parents=True, exist_ok=True)
    BEST_PATH.write_text(json.dumps({
        "params": study.best_params,
        "holdout_auc": study.best_value,
        "baseline_holdout_auc": study.trials[0].value,
        "best_trial": study.best_trial.number,
        "n_trials": len(study.trials),
        "search_lr": SEARCH_LR,
    }, indent=2))
    print(f"best holdout AUC {study.best_value:.6f} vs baseline params "
          f"{study.trials[0].value:.6f}; saved to {BEST_PATH}")


def stage_final(train, test, feats):
    best = json.loads(BEST_PATH.read_text())["params"]
    params = {**PARAMS, **best, "learning_rate": FINAL_LR}
    run_cv("lgb_tuned", with_target_encoding(make_fit_predict(params, early_stopping=300)),
           train, test, feats, notes=f"best FE set, Optuna params, lr {FINAL_LR}")


if __name__ == "__main__":
    stages = sys.argv[1:] or ["lr", "search", "final"]
    train, test, feats = build(*load_data())
    for s in stages:
        {"lr": stage_lr, "search": stage_search, "final": stage_final}[s](train, test, feats)
