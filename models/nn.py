"""Neural network (MLP) on the engineered features plus a learned embedding for
every raw column value (numeric columns too, e.g. each `duration` value gets its
own vector). Embeddings let it learn its own per-value representations rather
than relying only on the target encodings, which should make it differ from
the tree models.

Run from the project root:  python -m models.nn
"""
import copy
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from models.lgb_tune import build
from src.config import BASE_FEATURES, SEED
from src.cv import run_cv
from src.data import load_data
from src.features import add_pair_keys, with_target_encoding
from src.preprocess import dense_matrices, encode_with_vocab, value_vocab

CFG = {
    "hidden": (512, 256),
    "dropout": 0.25,
    "lr": 1e-3,
    "weight_decay": 1e-5,
    "batch_size": 1024,
    "max_epochs": 25,
    "patience": 3,
    "min_count": 5,
}


def emb_dim(n):
    return int(min(16, max(4, round(1.6 * n ** 0.56))))


class Net(nn.Module):
    def __init__(self, cards, n_dense, hidden, dropout):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(n, emb_dim(n)) for n in cards])
        layers, d = [], sum(emb_dim(n) for n in cards) + n_dense
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.SiLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, idx, dense):
        e = [emb(idx[:, j]) for j, emb in enumerate(self.embs)]
        return self.mlp(torch.cat(e + [dense], dim=1)).squeeze(1)


def _predict(model, idx, dense, bs=8192):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            out.append(torch.sigmoid(model(idx[i:i + bs], dense[i:i + bs])))
    return torch.cat(out).numpy()


def fit_predict(X_tr, y_tr, X_va, y_va, X_te):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    t0 = time.time()

    A_tr, A_va, A_te, _ = dense_matrices(X_tr, y_tr, X_va, X_te)
    vocabs = [value_vocab(X_tr[c].to_numpy(), CFG["min_count"]) for c in BASE_FEATURES]
    def idx(X):
        return torch.from_numpy(np.column_stack(
            [encode_with_vocab(X[c].to_numpy(), v) for c, v in zip(BASE_FEATURES, vocabs)]))
    I_tr, I_va, I_te = idx(X_tr), idx(X_va), idx(X_te)
    D_tr, D_va, D_te = (torch.from_numpy(a) for a in (A_tr, A_va, A_te))
    y_t = torch.from_numpy(np.asarray(y_tr, dtype=np.float32))

    model = Net([len(v) + 1 for v in vocabs], A_tr.shape[1], CFG["hidden"], CFG["dropout"])
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=1)
    loss_fn = nn.BCEWithLogitsLoss()

    best_auc, best_state, best_epoch, bad = -1.0, None, 0, 0
    n = len(y_t)
    for epoch in range(CFG["max_epochs"]):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, CFG["batch_size"]):
            b = perm[i:i + CFG["batch_size"]]
            opt.zero_grad()
            loss_fn(model(I_tr[b], D_tr[b]), y_t[b]).backward()
            opt.step()
        auc = roc_auc_score(y_va, _predict(model, I_va, D_va))
        sched.step(auc)
        if auc > best_auc:
            best_auc, best_state, best_epoch, bad = auc, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            bad += 1
            if bad >= CFG["patience"]:
                break

    model.load_state_dict(best_state)
    return (
        _predict(model, I_va, D_va),
        _predict(model, I_te, D_te),
        {"best_epoch": best_epoch, "epochs_run": epoch + 1, "fit_s": round(time.time() - t0)},
    )


if __name__ == "__main__":
    torch.set_num_threads(max(1, torch.get_num_threads()))
    train, test, feats = build(*load_data())
    pairs = add_pair_keys(train, test)
    run_cv("nn_pairs", with_target_encoding(fit_predict, cols=BASE_FEATURES + pairs, drop=pairs),
           train, test, feats + pairs,
           notes=f"MLP {CFG['hidden']} + per-value embeddings of 16 raw columns, best FE set + 120 pair TEs")
