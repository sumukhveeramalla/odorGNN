"""Dataset loading, label filtering and scaffold splitting."""
from __future__ import annotations

import random
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from .features import add_geometry, embed_conformer, mol_to_graph, morgan_fp


def load_labels(csv_path: str, smiles_col: str = "nonStereoSMILES", min_pos: int = 20):
    """Return (smiles list, Y [N, C] array, label names). Keeps labels with >= min_pos positives."""
    df = pd.read_csv(csv_path)
    label_cols = [c for c in df.columns if c not in (smiles_col, "descriptors")]
    ok = df[smiles_col].map(lambda s: Chem.MolFromSmiles(s) is not None)
    df = df[ok].reset_index(drop=True)
    Y = df[label_cols].values.astype(np.float32)
    keep = Y.sum(0) >= min_pos
    return df[smiles_col].tolist(), Y[:, keep], [c for c, k in zip(label_cols, keep) if k]


def scaffold(smiles: str) -> str:
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(smiles=smiles, includeChirality=False)
    except Exception:
        return smiles


def scaffold_split(smiles, frac=(0.8, 0.1, 0.1), seed: int = 0):
    """Balanced scaffold split (Chemprop-style).

    Molecules sharing a Bemis-Murcko scaffold always land in the same split, so
    test scaffolds are never seen in training. Large scaffold groups are placed
    first (shuffled), then small ones (shuffled); different seeds give different splits.
    Acyclic molecules all share the empty scaffold "" and form one large group.
    """
    groups = defaultdict(list)
    for i, s in enumerate(smiles):
        groups[scaffold(s)].append(i)
    n = len(smiles)
    n_train, n_val = int(frac[0] * n), int(frac[1] * n)
    sets = list(groups.values())
    big = [g for g in sets if len(g) > n_val / 2]
    small = [g for g in sets if len(g) <= n_val / 2]
    rng = random.Random(seed)
    rng.shuffle(big); rng.shuffle(small)
    train, val, test = [], [], []
    for g in big + small:
        if len(train) + len(g) <= n_train:
            train += g
        elif len(val) + len(g) <= n_val:
            val += g
        else:
            test += g
    return np.array(train), np.array(val), np.array(test)


def random_split(n, frac=(0.8, 0.1, 0.1), seed=0):
    idx = np.random.default_rng(seed).permutation(n)
    a, b = int(frac[0] * n), int((frac[0] + frac[1]) * n)
    return idx[:a], idx[a:b], idx[b:]


def build_graphs(smiles, Y, chiral=False, fingerprints=False, geometry=False, conf_seed=0):
    """List of PyG Data objects with y [1, C]; optional Morgan fp and 3D geometry."""
    graphs, n_fail_conf = [], 0
    for s, y in zip(smiles, Y):
        g = mol_to_graph(s, chiral=chiral)
        g.y = torch.tensor(y, dtype=torch.float).unsqueeze(0)
        if fingerprints:
            g.fp = torch.tensor(morgan_fp(s, chiral=chiral)).unsqueeze(0)
        if geometry:
            pos = embed_conformer(s, seed=conf_seed)
            if pos is None or len(pos) != g.num_nodes:
                n_fail_conf += 1
                pos = np.random.default_rng(0).normal(size=(g.num_nodes, 3)).astype(np.float32)
            add_geometry(g, pos)
        graphs.append(g)
    if geometry:
        print(f"[build_graphs] conformer embedding failed for {n_fail_conf}/{len(smiles)} molecules (random coords used)")
    return graphs
