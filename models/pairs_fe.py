"""Best feature set + target encoding of all 120 column pairs (e.g. month x day),
re-run for the strongest models. The pair keys are only used to compute the
encodings; the models see the 120 encoded columns (191 features in total).

Run from the project root:
    python -m models.pairs_fe                 # both models
    python -m models.pairs_fe lgb_pairs       # just one
"""
import json
import sys

from models import xgb_fe
from models.lgb_baseline import PARAMS as LGB_PARAMS
from models.lgb_baseline import make_fit_predict as lgb_make_fit_predict
from models.lgb_tune import BEST_PATH, FINAL_LR, build
from src.config import BASE_FEATURES
from src.cv import run_cv
from src.data import load_data
from src.features import add_pair_keys, with_target_encoding


def lgb_pairs():
    params = {**LGB_PARAMS, **json.loads(BEST_PATH.read_text())["params"], "learning_rate": FINAL_LR}
    return lgb_make_fit_predict(params, early_stopping=300), "tuned LightGBM params, lr 0.02"


def xgb_pairs():
    return xgb_fe.make_fit_predict(xgb_fe.PARAMS), "XGBoost untuned, lr 0.02"


MODELS = {"lgb_pairs": lgb_pairs, "xgb_pairs": xgb_pairs}


if __name__ == "__main__":
    names = sys.argv[1:] or list(MODELS)
    train, test, feats = build(*load_data())
    pairs = add_pair_keys(train, test)
    for name in names:
        fp, desc = MODELS[name]()
        run_cv(name, with_target_encoding(fp, cols=BASE_FEATURES + pairs, drop=pairs),
               train, test, feats + pairs, notes=f"best FE set + TE of 120 column pairs, {desc}")
