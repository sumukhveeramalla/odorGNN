"""Interpretation: integrated-gradients atom attributions and chemistry sanity checks."""
from __future__ import annotations

import numpy as np
import torch
from rdkit import Chem
from torch_geometric.data import Batch

ESTER = Chem.MolFromSmarts("[CX3](=O)[OX2][#6]")


def integrated_gradients(model, graph, label_idx, steps=50):
    """Atom attributions for one label logit (Sundararajan et al. 2017).

    Baseline = all-zero node features; the path is linear in node features with
    graph structure (and bond features / geometry) held fixed. Returns one score
    per atom: IG summed over that atom's feature dimensions.
    """
    model.eval()
    b = Batch.from_data_list([graph])
    x = b.x
    base = torch.zeros_like(x)
    alphas = torch.linspace(1.0 / steps, 1.0, steps)
    grads = torch.zeros_like(x)
    for a in alphas:
        xi = (base + a * (x - base)).requires_grad_(True)
        logit, _ = model(b, x=xi)
        g, = torch.autograd.grad(logit[0, label_idx], xi)
        grads += g
    ig = (x - base) * grads / steps
    return ig.sum(1).detach().numpy()


def top_atom_hits(model, graphs, label_idx, atom_test, max_mols=200, steps=32):
    """For molecules carrying label `label_idx` that contain at least one atom passing
    `atom_test(mol, atom_idx)`: fraction whose top-attributed atom passes the test,
    versus the fraction expected if the top atom were chosen uniformly at random."""
    hit, chance, n = 0, 0.0, 0
    for g in graphs:
        if g.y[0, label_idx] < 1:
            continue
        mol = Chem.MolFromSmiles(g.smiles)
        ok = np.array([atom_test(mol, i) for i in range(mol.GetNumAtoms())])
        if ok.sum() == 0 or ok.all():
            continue
        att = integrated_gradients(model, g, label_idx, steps=steps)
        hit += bool(ok[int(np.argmax(att))])
        chance += ok.mean()
        n += 1
        if n >= max_mols:
            break
    return {"n_molecules": n, "top_atom_hit_rate": hit / max(n, 1), "chance_rate": chance / max(n, 1)}


def is_sulfur(mol, i):
    return mol.GetAtomWithIdx(i).GetSymbol() == "S"


def in_ester(mol, i):
    return any(i in m for m in mol.GetSubstructMatches(ESTER))


def draw_attribution(smiles, weights, path, size=(360, 300)):
    from rdkit.Chem.Draw import SimilarityMaps, rdMolDraw2D
    mol = Chem.MolFromSmiles(smiles)
    d = rdMolDraw2D.MolDraw2DCairo(*size)
    w = np.asarray(weights, dtype=float)
    w = w / (np.abs(w).max() + 1e-9)
    SimilarityMaps.GetSimilarityMapFromWeights(mol, w.tolist(), draw2d=d)
    d.FinishDrawing()
    with open(path, "wb") as f:
        f.write(d.GetDrawingText())
