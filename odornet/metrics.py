"""Evaluation: mean AUROC over defined labels, macro-F1 with per-label thresholds tuned on validation."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score


def per_label_auroc(y, p):
    """AUROC per label; NaN where the label has only one class in y (undefined)."""
    out = np.full(y.shape[1], np.nan)
    for c in range(y.shape[1]):
        if 0 < y[:, c].sum() < len(y):
            out[c] = roc_auc_score(y[:, c], p[:, c])
    return out


def mean_auroc(y, p):
    a = per_label_auroc(y, p)
    return float(np.nanmean(a)), int(np.isfinite(a).sum())


def tune_thresholds(y_val, p_val, grid=np.linspace(0.02, 0.98, 49)):
    """Per-label threshold maximising F1 on validation; 0.5 for labels with no val positives."""
    th = np.full(y_val.shape[1], 0.5)
    for c in range(y_val.shape[1]):
        if y_val[:, c].sum() == 0:
            continue
        f1s = [f1_score(y_val[:, c], p_val[:, c] >= t, zero_division=0) for t in grid]
        th[c] = grid[int(np.argmax(f1s))]
    return th


def macro_f1(y, p, th):
    """Macro-F1 over labels with at least one positive in y."""
    has = y.sum(0) > 0
    pred = p >= th[None, :]
    f = [f1_score(y[:, c], pred[:, c], zero_division=0) for c in np.where(has)[0]]
    return float(np.mean(f))


def evaluate(y_val, p_val, y_test, p_test):
    th = tune_thresholds(y_val, p_val)
    auc, n_def = mean_auroc(y_test, p_test)
    return {"test_auroc": auc, "test_macro_f1": macro_f1(y_test, p_test, th), "n_labels_auroc_defined": n_def,
            "val_auroc": mean_auroc(y_val, p_val)[0]}
