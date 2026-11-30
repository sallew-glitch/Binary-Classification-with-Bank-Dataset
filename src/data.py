import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.config import (
    CAT_COLS, COMP_DIR, FOLDS_PATH, ID, N_FOLDS, ORIG_PATH, SEED, TARGET,
)


def load_data():
    """Return (train, test, orig) with the target as 0/1 ints and categorical
    columns as pandas 'category' dtype sharing one set of categories across
    all three frames, so codes mean the same thing everywhere."""
    train = pd.read_csv(COMP_DIR / "train.csv")
    test = pd.read_csv(COMP_DIR / "test.csv")
    orig = pd.read_csv(ORIG_PATH, sep=";")
    orig[TARGET] = (orig[TARGET] == "yes").astype(int)

    for col in CAT_COLS:
        cats = sorted(
            set(train[col].unique()) | set(test[col].unique()) | set(orig[col].unique())
        )
        dtype = pd.CategoricalDtype(cats)
        for df in (train, test, orig):
            df[col] = df[col].astype(dtype)

    return train, test, orig


def get_folds(train):
    """Fixed stratified fold assignment, created once and reused by every
    model so their OOF predictions are comparable and stackable."""
    if FOLDS_PATH.exists():
        folds = pd.read_csv(FOLDS_PATH)
        if len(folds) == len(train) and (folds[ID].values == train[ID].values).all():
            return folds["fold"].values
        raise ValueError(f"{FOLDS_PATH} does not match train.csv; delete it to regenerate.")

    fold = np.full(len(train), -1, dtype=int)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for k, (_, va_idx) in enumerate(skf.split(train, train[TARGET])):
        fold[va_idx] = k
    pd.DataFrame({ID: train[ID], "fold": fold}).to_csv(FOLDS_PATH, index=False)
    return fold
