"""Logistic regression on the full engineered feature set (incl. target encoding
of all 120 column pairs). Very different from the tree models: it is additive
on the logit scale, so all interactions must come from the pair encodings.
Its value is mainly as a diverse member of the stack.

Run from the project root:  python -m models.logreg
"""
import time

from sklearn.linear_model import LogisticRegression

from models.lgb_tune import build
from src.config import BASE_FEATURES
from src.cv import run_cv
from src.data import load_data
from src.features import add_pair_keys, with_target_encoding
from src.preprocess import dense_matrices

C = 1.0


def fit_predict(X_tr, y_tr, X_va, y_va, X_te):
    t = time.time()
    A_tr, A_va, A_te, names = dense_matrices(X_tr, y_tr, X_va, X_te)
    model = LogisticRegression(C=C, max_iter=3000)
    model.fit(A_tr, y_tr)
    return (
        model.predict_proba(A_va)[:, 1],
        model.predict_proba(A_te)[:, 1],
        {"n_inputs": len(names), "n_iter": int(model.n_iter_[0]), "fit_s": round(time.time() - t)},
    )


if __name__ == "__main__":
    train, test, feats = build(*load_data())
    pairs = add_pair_keys(train, test)
    run_cv("logreg_pairs", with_target_encoding(fit_predict, cols=BASE_FEATURES + pairs, drop=pairs),
           train, test, feats + pairs, notes=f"logistic regression C={C}, best FE set + 120 pair TEs, one-hot cats")
