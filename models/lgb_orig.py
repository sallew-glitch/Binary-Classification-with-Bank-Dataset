"""Same model and params as lgb_baseline, but the original UCI dataset is
appended to every training fold. Isolates the effect of the original data.

Run from the project root:  python -m models.lgb_orig
"""
from models.lgb_baseline import fit_predict
from src.config import BASE_FEATURES
from src.cv import run_cv
from src.data import load_data

if __name__ == "__main__":
    train, test, orig = load_data()
    run_cv("lgb_orig", fit_predict, train, test, BASE_FEATURES, orig=orig,
           notes="lgb_baseline + original data appended to train folds")
