"""LightGBM feature-engineering ablations. Same model/params as lgb_baseline,
so any CV change comes from the features alone. Each step adds one group.

Run from the project root:
    python -m models.lgb_fe                      # all variants
    python -m models.lgb_fe lgb_fe_orig          # just one
"""
import sys

from models.lgb_baseline import fit_predict
from src.config import BASE_FEATURES
from src.cv import run_cv
from src.data import load_data
from src.features import add_freq, add_orig_stats, with_target_encoding

VARIANTS = {
    "lgb_fe_orig":         dict(orig_stats=True, freq=False, te=False),
    "lgb_fe_orig_freq":    dict(orig_stats=True, freq=True,  te=False),
    "lgb_fe_orig_freq_te": dict(orig_stats=True, freq=True,  te=True),
}


def run_variant(name, train, test, orig, orig_stats, freq, te):
    train, test = train.copy(), test.copy()
    features = list(BASE_FEATURES)
    if orig_stats:
        features += add_orig_stats(train, test, orig)
    if freq:
        features += add_freq(train, test)
    fp = with_target_encoding(fit_predict) if te else fit_predict
    groups = [g for g, on in (("orig_stats", orig_stats), ("freq", freq), ("te", te)) if on]
    return run_cv(name, fp, train, test, features, notes="base + " + " + ".join(groups))


if __name__ == "__main__":
    names = sys.argv[1:] or list(VARIANTS)
    train, test, orig = load_data()
    for name in names:
        run_variant(name, train, test, orig, **VARIANTS[name])
