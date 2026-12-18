"""Atom / bond featurisation: SMILES -> PyTorch Geometric graph.

With chiral=True, atoms get absolute CIP labels (R / S / none) and bonds get
CIP E / Z labels. These are what make a 2D graph able to tell enantiomers apart:
a plain 2D graph (chiral=False) gives (R)- and (S)-carvone identical inputs.
"""
from __future__ import annotations

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem, rdCIPLabeler
from torch_geometric.data import Data

ELEMENTS = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "Si", "B", "Se", "Na", "K", "other"]
HYBRID = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
    "other",
]
BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]


def _one_hot(x, choices):
    v = [0.0] * len(choices)
    v[choices.index(x) if x in choices else len(choices) - 1] = 1.0
    return v


def atom_features(atom: Chem.Atom, chiral: bool = False) -> list[float]:
    f = []
    f += _one_hot(atom.GetSymbol(), ELEMENTS)                       # 15
    f += _one_hot(atom.GetDegree(), [0, 1, 2, 3, 4, 5, "other"])     # 7
    f += _one_hot(atom.GetFormalCharge(), [-1, 0, 1, "other"])       # 4
    f += _one_hot(atom.GetHybridization(), HYBRID)                   # 6
    f += [float(atom.GetIsAromatic())]                               # 1
    f += _one_hot(atom.GetTotalNumHs(), [0, 1, 2, 3, "other"])       # 5
    f += [float(atom.IsInRing())]                                    # 1
    if chiral:
        cip = atom.GetProp("_CIPCode") if atom.HasProp("_CIPCode") else "none"
        f += _one_hot(cip, ["R", "S", "none"])                       # 3
    return f


def bond_features(bond: Chem.Bond, chiral: bool = False) -> list[float]:
    f = _one_hot(bond.GetBondType(), BOND_TYPES)                     # 4
    f += [float(bond.GetIsConjugated()), float(bond.IsInRing())]     # 2
    if chiral:
        cip = bond.GetProp("_CIPCode") if bond.HasProp("_CIPCode") else "none"
        f += _one_hot(cip, ["E", "Z", "none"])                       # 3
    return f


def n_atom_features(chiral: bool = False) -> int:
    return 39 + (3 if chiral else 0)


def n_bond_features(chiral: bool = False) -> int:
    return 6 + (3 if chiral else 0)


def mol_to_graph(smiles: str, chiral: bool = False) -> Data | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    if chiral:
        rdCIPLabeler.AssignCIPLabels(mol)
    x = torch.tensor([atom_features(a, chiral) for a in mol.GetAtoms()], dtype=torch.float)
    src, dst, ea = [], [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bf = bond_features(b, chiral)
        src += [i, j]; dst += [j, i]; ea += [bf, bf]
    if src:
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        edge_attr = torch.tensor(ea, dtype=torch.float)
    else:  # single heavy atom (e.g. H2S)
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, n_bond_features(chiral)), dtype=torch.float)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, smiles=smiles)


def morgan_fp(smiles: str, radius: int = 2, n_bits: int = 2048, chiral: bool = False) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    gen = AllChem.GetMorganGenerator(radius=radius, fpSize=n_bits, includeChirality=chiral)
    return gen.GetFingerprintAsNumPy(mol).astype(np.float32)


def embed_conformer(smiles: str, seed: int = 0) -> np.ndarray | None:
    """One ETKDGv3 conformer; returns heavy-atom coordinates in RDKit atom order."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol, params) != 0:
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(mol, params) != 0:
            return None
    try:
        AllChem.MMFFOptimizeMolecule(mol, maxIters=200)
    except Exception:
        pass
    pos = mol.GetConformer().GetPositions()
    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    return pos[heavy].astype(np.float32)


def add_geometry(data: Data, pos: np.ndarray, cutoff: float = 6.0) -> Data:
    """Attach coordinates and all atom pairs within `cutoff` (Å) for 3D models."""
    p = torch.tensor(pos, dtype=torch.float)
    d = torch.cdist(p, p)
    mask = (d < cutoff) & ~torch.eye(len(p), dtype=torch.bool)
    data.pos = p
    data.radius_index = mask.nonzero().t().contiguous()  # 'index' in name -> PyG offsets it when batching
    return data
