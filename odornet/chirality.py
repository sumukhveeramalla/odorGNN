"""Enantiomer case study.

Builds a stereo-aware dataset from GoodScents (isomeric SMILES from PubChem CIDs,
descriptors mapped onto the 138-label vocabulary), finds enantiomer pairs (all
tetrahedral centres inverted, same constitution), holds out every pair member,
and scores models on whether they rank the right enantiomer higher for each label
on which the pair disagrees.

A model that gives both enantiomers identical predictions (plain 2D graph, Morgan
fingerprint without chirality, SchNet on distances) scores exactly 0.5.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from rdkit import Chem


def canon(s, iso=True):
    m = Chem.MolFromSmiles(s)
    return None if m is None else Chem.MolToSmiles(m, isomericSmiles=iso)


def mirror(s):
    m = Chem.MolFromSmiles(s)
    for a in m.GetAtoms():
        t = a.GetChiralTag()
        if t == Chem.ChiralType.CHI_TETRAHEDRAL_CW:
            a.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
        elif t == Chem.ChiralType.CHI_TETRAHEDRAL_CCW:
            a.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
    return Chem.MolToSmiles(m)


def load_goodscents_stereo(cache_dir, vocab):
    """Return (df with columns iso, flat, name; Y [N, C]) for GoodScents with stereo kept."""
    gm = pd.read_csv(f"{cache_dir}/goodscents_molecules.csv")
    gs = pd.read_csv(f"{cache_dir}/goodscents_stimuli.csv")
    gb = pd.read_csv(f"{cache_dir}/goodscents_behavior.csv")
    g = (gb.merge(gs[["Stimulus", "CID"]], on="Stimulus").merge(gm[["CID", "IsomericSMILES", "name"]], on="CID")
         .dropna(subset=["IsomericSMILES", "Descriptors"]))
    g["iso"] = g.IsomericSMILES.map(canon)
    g = g.dropna(subset=["iso"])
    g["flat"] = g.iso.map(lambda s: canon(s, False))
    vset = {v: i for i, v in enumerate(vocab)}
    # several catalogue entries can map to one structure: union their descriptors
    g["desc"] = g.Descriptors.map(lambda d: {x.strip() for x in d.split(";")})
    agg = g.groupby("iso").agg(flat=("flat", "first"), name=("name", "first"),
                               desc=("desc", lambda s: set().union(*s))).reset_index()
    Y = np.zeros((len(agg), len(vocab)), dtype=np.float32)
    for r, d in enumerate(agg.desc):
        for x in d:
            if x in vset:
                Y[r, vset[x]] = 1
    keep = Y.sum(1) > 0
    return agg[keep].reset_index(drop=True), Y[keep]


def find_pairs(df):
    pairs = []
    stereo = df[df.iso.str.contains("@")]
    for _, grp in stereo.groupby("flat"):
        ids = grp.index.tolist()
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                if mirror(df.iso[ids[a]]) == df.iso[ids[b]]:
                    pairs.append((ids[a], ids[b]))
    return pairs


def pair_split(df, pairs, val_frac=0.1, seed=0):
    """Test = all pair members. Train/val = everything else except molecules sharing
    a constitution (flat SMILES) with a pair member, so no stereo-variant leaks in."""
    test = sorted({i for p in pairs for i in p})
    banned = set(df.flat[test])
    rest = np.array([i for i in range(len(df)) if df.flat[i] not in banned])
    rng = np.random.default_rng(seed)
    rng.shuffle(rest)
    n_val = int(val_frac * len(rest))
    return rest[n_val:], rest[:n_val], np.array(test)


def pair_ranking_accuracy(P, Y, pairs, row_of):
    """Over every (pair, label) where exactly one enantiomer has the label: 1 if the model
    gives that enantiomer the higher probability, 0 if lower, 0.5 if tied (|diff| < 1e-6)."""
    scores, any_diff, pair_id, label_id = [], [], [], []
    for k, (a, b) in enumerate(pairs):
        ra, rb = row_of[a], row_of[b]
        any_diff.append(np.abs(P[ra] - P[rb]).max() > 1e-6)
        for c in np.where(Y[a] != Y[b])[0]:
            pos, neg = (ra, rb) if Y[a, c] == 1 else (rb, ra)
            d = P[pos, c] - P[neg, c]
            scores.append(0.5 if abs(d) < 1e-6 else float(d > 0))
            pair_id.append(k); label_id.append(c)
    pair_ranking_accuracy.last_detail = (np.array(pair_id), np.array(label_id))
    return np.array(scores), float(np.mean(any_diff))


def pair_bootstrap_ci(scores, pair_id, n_boot=5000, seed=0):
    """95 % CI of mean ranking accuracy, resampling whole enantiomer pairs (cases within
    a pair are not independent)."""
    rng = np.random.default_rng(seed)
    ids = np.unique(pair_id)
    by = {i: scores[pair_id == i] for i in ids}
    means = []
    for _ in range(n_boot):
        pick = rng.choice(ids, len(ids), replace=True)
        means.append(np.concatenate([by[i] for i in pick]).mean())
    return np.percentile(means, [2.5, 97.5])
