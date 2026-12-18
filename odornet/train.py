"""Training loop with early stopping on validation mean AUROC."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from .losses import (cooccurrence_reg, focal_loss, jaccard_contrastive, label_correlation, label_weights,
                     weighted_bce)
from .metrics import mean_auroc


@torch.no_grad()
def predict(model, graphs, batch_size=256):
    model.eval()
    P, Z = [], []
    for b in DataLoader(graphs, batch_size=batch_size):
        logits, z = model(b)
        P.append(torch.sigmoid(logits)); Z.append(z)
    return torch.cat(P).numpy(), torch.cat(Z).numpy()


def fit(model, train, val, loss="wbce", contrastive=0.0, cooc=0.0, epochs=100, patience=15, lr=1e-3,
        weight_decay=1e-5, batch_size=64, seed=0, verbose=True):
    torch.manual_seed(seed); np.random.seed(seed)
    Ytr = torch.cat([g.y for g in train])
    w = label_weights(Ytr)
    corr_t = label_correlation(Ytr) if cooc > 0 else None
    y_val = torch.cat([g.y for g in val]).numpy()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loader = DataLoader(train, batch_size=batch_size, shuffle=True, drop_last=True,
                        generator=torch.Generator().manual_seed(seed))
    best, best_state, bad, hist = -1.0, None, 0, []
    for ep in range(epochs):
        t0 = time.time(); model.train(); tot = 0.0
        for b in loader:
            logits, z = model(b)
            L = weighted_bce(logits, b.y, w) if loss == "wbce" else focal_loss(logits, b.y, w)
            if contrastive > 0:
                L = L + contrastive * jaccard_contrastive(z, b.y)
            if cooc > 0:
                L = L + cooc * cooccurrence_reg(logits, corr_t)
            opt.zero_grad(); L.backward(); opt.step(); tot += L.item()
        p_val, _ = predict(model, val)
        auc, _ = mean_auroc(y_val, p_val)
        hist.append({"epoch": ep, "loss": tot / max(len(loader), 1), "val_auroc": auc})
        if verbose and (ep % 10 == 0 or ep == epochs - 1):
            print(f"  ep {ep:3d} loss {hist[-1]['loss']:.4f} val AUROC {auc:.4f} ({time.time() - t0:.1f}s)", flush=True)
        if auc > best:
            best, best_state, bad = auc, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, hist
