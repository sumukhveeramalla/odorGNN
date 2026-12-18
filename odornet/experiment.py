"""High-level experiment runners shared by the CLI scripts."""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier

from .features import n_atom_features, n_bond_features
from .metrics import evaluate, per_label_auroc
from .models import build_model
from .train import fit, predict


def run_rf(graphs, idx, seed=0, n_estimators=300, n_jobs=2):
    """Multi-output random forest on Morgan bits. min_samples_leaf=2 keeps the 138-output
    trees small enough for a laptop's memory."""
    tr, va, te = idx
    X = torch.cat([g.fp for g in graphs]).numpy()
    Y = torch.cat([g.y for g in graphs]).numpy()
    rf = RandomForestClassifier(n_estimators=n_estimators, n_jobs=n_jobs, random_state=seed, min_samples_leaf=2)
    rf.fit(X[tr], Y[tr])

    def proba(Xs):
        out = []
        for p in rf.predict_proba(Xs):
            out.append(p[:, 1] if p.shape[1] == 2 else np.zeros(len(Xs)))
        return np.stack(out, 1)

    p_va, p_te = proba(X[va]), proba(X[te])
    res = evaluate(Y[va], p_va, Y[te], p_te)
    return res, p_te, None, rf


def run_torch(name, graphs, idx, seed=0, chiral=False, loss="wbce", contrastive=0.0, cooc=0.0, epochs=100,
              patience=15, verbose=False, **model_kw):
    tr, va, te = idx
    n_labels = graphs[0].y.shape[1]
    torch.manual_seed(seed)
    model = build_model(name, n_labels, n_atom_features(chiral), n_bond_features(chiral), **model_kw)
    G = lambda ix: [graphs[i] for i in ix]
    t0 = time.time()
    model, hist = fit(model, G(tr), G(va), loss=loss, contrastive=contrastive, cooc=cooc, epochs=epochs,
                      patience=patience, seed=seed, verbose=verbose)
    p_va, _ = predict(model, G(va))
    p_te, z_te = predict(model, G(te))
    Y = torch.cat([g.y for g in graphs]).numpy()
    res = evaluate(Y[va], p_va, Y[te], p_te)
    res["epochs_run"] = len(hist)
    res["train_seconds"] = round(time.time() - t0, 1)
    return res, p_te, z_te, model


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def per_label_table(Y_te, p_te, labels):
    return dict(zip(labels, per_label_auroc(Y_te, p_te).tolist()))
