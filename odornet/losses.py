"""Loss functions for imbalanced multi-label odor prediction."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def label_weights(Y_train: torch.Tensor) -> torch.Tensor:
    """w_c ∝ 1/sqrt(freq_c), normalised to mean 1 (as in the proposal)."""
    freq = Y_train.mean(0).clamp_min(1e-4)
    w = freq.rsqrt()
    return w / w.mean()


def weighted_bce(logits, y, w):
    return (F.binary_cross_entropy_with_logits(logits, y, reduction="none") * w).mean()


def focal_loss(logits, y, w=None, gamma: float = 2.0):
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    p_t = torch.exp(-bce)
    loss = (1 - p_t) ** gamma * bce
    if w is not None:
        loss = loss * w
    return loss.mean()


def jaccard_contrastive(z, y, tau: float = 0.1):
    """Soft-target contrastive loss on the embedding.

    Target distribution for anchor i over the other batch members j is proportional
    to the Jaccard similarity of their label sets; the model distribution is a softmax
    of cosine similarity / tau. Pulls together molecules that share descriptors.
    """
    z = F.normalize(z, dim=1)
    inter = y @ y.t()
    union = y.sum(1, keepdim=True) + y.sum(1) - inter
    jac = inter / union.clamp_min(1)
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    jac = jac.masked_fill(eye, 0)
    has_pos = jac.sum(1) > 0
    if has_pos.sum() == 0:
        return z.sum() * 0
    target = jac[has_pos] / jac[has_pos].sum(1, keepdim=True)
    logits = (z @ z.t() / tau).masked_fill(eye, -1e9)[has_pos]
    return -(target * F.log_softmax(logits, dim=1)).sum(1).mean()


def cooccurrence_reg(logits, target_corr):
    """Penalise mismatch between the batch's predicted label-correlation matrix and
    the label-correlation matrix measured on the training set."""
    p = torch.sigmoid(logits)
    p = p - p.mean(0, keepdim=True)
    cov = p.t() @ p / max(len(p) - 1, 1)
    sd = cov.diag().clamp_min(1e-6).sqrt()
    corr = cov / (sd[:, None] * sd[None, :])
    return ((corr - target_corr) ** 2).mean()


def label_correlation(Y: torch.Tensor) -> torch.Tensor:
    Yc = Y - Y.mean(0, keepdim=True)
    cov = Yc.t() @ Yc / (len(Y) - 1)
    sd = cov.diag().clamp_min(1e-6).sqrt()
    return cov / (sd[:, None] * sd[None, :])
