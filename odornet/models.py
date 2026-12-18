"""Models. Every model's forward(batch) returns (logits [B, C], z [B, d]);
z is the penultimate-layer embedding used as the "odor map"."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GINEConv, GPSConv, global_max_pool, global_mean_pool
from torch_geometric.nn.models.schnet import GaussianSmearing, InteractionBlock


def mlp(i, h, o, dropout=0.0):
    return nn.Sequential(nn.Linear(i, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout), nn.Linear(h, o))


class Readout(nn.Module):
    """mean||max pooling -> embedding z -> per-label logits."""

    def __init__(self, hidden, n_labels, z_dim=128, dropout=0.2):
        super().__init__()
        self.to_z = nn.Sequential(nn.Linear(2 * hidden, z_dim), nn.BatchNorm1d(z_dim), nn.ReLU(), nn.Dropout(dropout))
        self.head = nn.Linear(z_dim, n_labels)

    def forward(self, h, batch):
        z = self.to_z(torch.cat([global_mean_pool(h, batch), global_max_pool(h, batch)], dim=1))
        return self.head(z), z


class FingerprintMLP(nn.Module):
    def __init__(self, n_bits, n_labels, hidden=512, z_dim=128, dropout=0.3):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(n_bits, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, z_dim), nn.BatchNorm1d(z_dim), nn.ReLU(), nn.Dropout(dropout))
        self.head = nn.Linear(z_dim, n_labels)

    def forward(self, data):
        z = self.body(data.fp)
        return self.head(z), z


class GNN(nn.Module):
    """kind in {'gcn', 'gps'}.

    gcn : GCNConv (Kipf & Welling 2017) with residual connections; ignores bond features.
    gps : graph transformer, GraphGPS layer (Rampášek et al. 2022) = GINE local message
          passing on bonds (uses bond features) + global multi-head self-attention over all atoms.
    """

    def __init__(self, kind, in_dim, edge_dim, n_labels, hidden=96, layers=4, dropout=0.2, z_dim=128, heads=4):
        super().__init__()
        self.kind, self.layers = kind, layers
        self.node_enc = nn.Linear(in_dim, hidden)
        self.edge_enc = nn.Linear(edge_dim, hidden) if kind == "gps" else None
        self.convs, self.norms = nn.ModuleList(), nn.ModuleList()
        for _ in range(layers):
            if kind == "gcn":
                conv = GCNConv(hidden, hidden)
            elif kind == "gps":
                local = GINEConv(mlp(hidden, hidden, hidden), edge_dim=hidden)
                conv = GPSConv(hidden, local, heads=heads, dropout=dropout, attn_type="multihead")
            else:
                raise ValueError(kind)
            self.convs.append(conv)
            self.norms.append(nn.Identity() if kind == "gps" else nn.BatchNorm1d(hidden))
        self.dropout = dropout
        self.readout = Readout(hidden, n_labels, z_dim, dropout)

    def node_embeddings(self, data, x=None):
        x = data.x if x is None else x
        h = self.node_enc(x)
        ei, batch = data.edge_index, data.batch
        e =self.edge_enc(data.edge_attr) if self.edge_enc is not None else None
        for conv, norm in zip(self.convs, self.norms):
            if self.kind == "gps":
                h = conv(h, ei, batch, edge_attr=e)
            else:
                h = h + F.dropout(F.relu(norm(conv(h, ei))), self.dropout, self.training)  # residual
        return h

    def forward(self, data, x=None):
        return self.readout(self.node_embeddings(data, x), data.batch)


class SchNetOdor(nn.Module):
    """SchNet-style 3D model (Schütt et al. 2017) on one RDKit conformer.

    Messages depend only on interatomic distances, so the model is invariant to
    rotation, translation AND reflection: mirror-image conformers give identical
    outputs. It therefore cannot separate enantiomers. Used here as a negative control.
    """

    def __init__(self, in_dim, n_labels, hidden=96, filters=96, interactions=4, gaussians=50, cutoff=6.0,
                 z_dim=128, dropout=0.2):
        super().__init__()
        self.node_enc = nn.Linear(in_dim, hidden)
        self.rbf = GaussianSmearing(0.0, cutoff, gaussians)
        self.blocks = nn.ModuleList([InteractionBlock(hidden, gaussians, filters, cutoff) for _ in range(interactions)])
        self.readout = Readout(hidden, n_labels, z_dim, dropout)

    def node_embeddings(self, data, x=None):
        x = data.x if x is None else x
        h = self.node_enc(x)
        i, j = data.radius_index
        dist = (data.pos[i] - data.pos[j]).norm(dim=-1)
        rbf = self.rbf(dist)
        for blk in self.blocks:
            h = h + blk(h, data.radius_index, dist, rbf)
        return h

    def forward(self, data, x=None):
        return self.readout(self.node_embeddings(data, x), data.batch)


def build_model(name, n_labels, in_dim, edge_dim, n_bits=2048, **kw):
    if name == "fp_mlp":
        return FingerprintMLP(n_bits, n_labels)
    if name == "schnet":
        return SchNetOdor(in_dim, n_labels, **kw)
    return GNN(name, in_dim, edge_dim, n_labels, **kw)
