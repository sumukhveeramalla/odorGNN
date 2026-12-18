"""Post-hoc analyses on the trained benchmark models (seed-0 split by default).

Writes to --out:
  per_label_summary.csv   mean test AUROC per label per model across seeds, with prevalence
  embedding_all.npz       z for every molecule from the chosen GNN (+ labels, test mask)
  odor_map_neighbours.csv label-set Jaccard of k nearest neighbours: embedding vs Morgan/Tanimoto
  keller_probe.csv        ridge probe from frozen z (or Morgan bits) to Keller 2016 ratings, CV Pearson r
  attribution.csv         integrated-gradients chemistry checks (sulfur->alliaceous, ester->fruity)
  attribution_examples/   PNG atom-attribution maps

Example:
    python scripts/run_analysis.py --data data/curated_GS_LF_merged_4983.csv --raw data/raw \
        --bench results/benchmark --model gps --out results/analysis
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from odornet import data as D  # noqa: E402
from odornet import interpret as I  # noqa: E402
from odornet.features import morgan_fp, n_atom_features, n_bond_features  # noqa: E402
from odornet.models import build_model  # noqa: E402
from odornet.train import predict  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--raw", required=True, help="folder with keller_{molecules,stimuli,behavior}.csv")
p.add_argument("--bench", required=True)
p.add_argument("--model", default="gps")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--hidden", type=int, default=96)
p.add_argument("--k", type=int, default=10)
p.add_argument("--out", default="results/analysis")
a = p.parse_args()
os.makedirs(f"{a.out}/attribution_examples", exist_ok=True)
torch.manual_seed(0)

smiles, Y, labels = D.load_labels(a.data, min_pos=20)
graphs = D.build_graphs(smiles, Y)
tr, va, te = D.scaffold_split(smiles, seed=a.seed)

# 1. per-label summary -------------------------------------------------------
pl = pd.read_csv(f"{a.bench}/per_label.csv")
summ = pl.groupby(["model", "label"]).test_auroc.agg(["mean", "std", "count"]).reset_index()
summ["prevalence"] = summ.label.map(dict(zip(labels, Y.mean(0))))
summ.to_csv(f"{a.out}/per_label_summary.csv", index=False)

# 2. embeddings --------------------------------------------------------------
model = build_model(a.model, len(labels), n_atom_features(False), n_bond_features(False), hidden=a.hidden)
model.load_state_dict(torch.load(f"{a.bench}/{a.model}_seed{a.seed}.pt"))
model.eval()
_, Z = predict(model, graphs)
test_mask = np.zeros(len(smiles), bool); test_mask[te] = True
np.savez_compressed(f"{a.out}/embedding_all.npz", z=Z, Y=Y, test_mask=test_mask, labels=np.array(labels))

# 3. odor-map neighbour check (test molecules, neighbours searched among test molecules) ----
def jacc(u, v):
    i = (u * v).sum(); n = ((u + v) > 0).sum()
    return i / n if n else 0.0

Zt = Z[te] / np.linalg.norm(Z[te], axis=1, keepdims=True)
cos = Zt @ Zt.T
np.fill_diagonal(cos, -np.inf)
fps = [AllChem.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprint(Chem.MolFromSmiles(smiles[i])) for i in te]
tan = np.array([DataStructs.BulkTanimotoSimilarity(f, fps) for f in fps])
np.fill_diagonal(tan, -np.inf)
rng = np.random.default_rng(0)
rows = []
for name, S in [("embedding_cosine", cos), ("morgan_tanimoto", tan), ("random", rng.random(cos.shape))]:
    vals = []
    for r in range(len(te)):
        nn_ = np.argsort(-S[r])[: a.k]
        vals.append(np.mean([jacc(Y[te[r]], Y[te[j]]) for j in nn_ if j != r]))
    rows.append({"neighbour_space": name, "k": a.k, "mean_label_jaccard": float(np.mean(vals)),
                 "sem": float(np.std(vals) / np.sqrt(len(vals))), "n_test": len(te)})
pd.DataFrame(rows).to_csv(f"{a.out}/odor_map_neighbours.csv", index=False)

# 4. Keller 2016 probe ---------------------------------------------------------
km = pd.read_csv(f"{a.raw}/keller_molecules.csv")
ks = pd.read_csv(f"{a.raw}/keller_stimuli.csv")
kb = pd.read_csv(f"{a.raw}/keller_behavior.csv", usecols=["Stimulus", "Subject", "MeasurementValue", "Value"])
smelled = kb[kb.MeasurementValue == "CAN OR CAN'T SMELL"]
smelled = smelled[smelled.Value == "I smell something"][["Stimulus", "Subject"]]
kb = kb.merge(smelled, on=["Stimulus", "Subject"])
kb["v"] = pd.to_numeric(kb.Value, errors="coerce")
kb = kb.dropna(subset=["v"])
# higher of the two concentrations per molecule
ks["CID"] = pd.to_numeric(ks.CIDs, errors="coerce")
hi = ks.sort_values("Concentration").groupby("CID").tail(1)[["Stimulus", "CID"]]
kb = kb.merge(hi, on="Stimulus")
targets = ["HOW PLEASANT IS THE SMELL?", "HOW STRONG IS THE SMELL?", "SWEET", "FRUIT", "GARLIC", "FISH", "FLOWER",
           "WOOD", "MUSKY", "BURNT", "SOUR", "DECAYED", "SWEATY", "CHEMICAL", "GRASS", "SPICES", "BAKERY", "EDIBLE",
           "COLD", "WARM", "ACID", "AMMONIA/URINOUS"]
T = kb[kb.MeasurementValue.isin(targets)].pivot_table(index="CID", columns="MeasurementValue", values="v", aggfunc="mean")
km = km.dropna(subset=["CanonicalSMILES"]).drop_duplicates("CID").set_index("CID")
T = T[T.index.isin(km.index)]
ksmi = [km.loc[c, "CanonicalSMILES"] for c in T.index]
kflat = [Chem.MolToSmiles(Chem.MolFromSmiles(s), isomericSmiles=False) if Chem.MolFromSmiles(s) else None for s in ksmi]
ok = [s is not None for s in kflat]
T, ksmi, kflat = T[ok], [s for s, o in zip(ksmi, ok) if o], [s for s in kflat if s]
# Only Keller molecules the model never trained or early-stopped on (almost all Keller
# molecules are also in GoodScents/Leffingwell, so "unseen" means: in the test part of this split
# or absent from the dataset). Repeated 5-fold CV; leave-one-out is avoided because it produces
# spurious negative correlations for targets without signal.
seen = {smiles[i] for i in np.concatenate([tr, va])}
held = np.array([s not in seen for s in kflat])
kg = D.build_graphs(kflat, np.zeros((len(kflat), len(labels)), np.float32))
_, Zk = predict(model, kg)
Xfp = np.stack([morgan_fp(s) for s in kflat])
prow = []
for feat, X in [("odor_map_z", Zk), ("morgan_bits", Xfp)]:
    for t in targets:
        y = T[t].values
        m = held & np.isfinite(y)
        rs = []
        for rep in range(20):
            reg = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 13)))
            pred = cross_val_predict(reg, X[m], y[m], cv=KFold(5, shuffle=True, random_state=rep))
            rs.append(np.corrcoef(pred, y[m])[0, 1])
        prow.append({"features": feat, "target": t, "n": int(m.sum()), "cv_r_mean": float(np.mean(rs)),
                     "cv_r_2p5": float(np.percentile(rs, 2.5)), "cv_r_97p5": float(np.percentile(rs, 97.5))})
pd.DataFrame(prow).to_csv(f"{a.out}/keller_probe_heldout.csv", index=False)

# 5. attribution chemistry checks (test molecules only) -------------------------
test_graphs = [graphs[i] for i in te]
arow = []
for lab, test, desc in [("alliaceous", I.is_sulfur, "top atom is sulfur"), ("garlic", I.is_sulfur, "top atom is sulfur"),
                        ("sulfurous", I.is_sulfur, "top atom is sulfur"), ("fruity", I.in_ester, "top atom in ester group")]:
    if lab not in labels:
        continue
    r = I.top_atom_hits(model, test_graphs, labels.index(lab), test)
    r.update(label=lab, check=desc)
    arow.append(r)
pd.DataFrame(arow).to_csv(f"{a.out}/attribution.csv", index=False)

# controls: is the top atom just "any heteroatom"? (should fail for unrelated labels)
is_hetero = lambda mol, i: mol.GetAtomWithIdx(i).GetSymbol() != "C"
s_idx = [labels.index(l) for l in ["alliaceous", "garlic", "sulfurous"] if l in labels]
no_s_label = [g for g in test_graphs if g.y[0, s_idx].sum() == 0]
ctrl = []


def hits_any(graphs_, test, li, max_mols=60):
    hit = chance = n = 0
    for g in graphs_:
        mol = Chem.MolFromSmiles(g.smiles)
        ok = np.array([test(mol, i) for i in range(mol.GetNumAtoms())])
        if ok.sum() == 0 or ok.all():
            continue
        att = I.integrated_gradients(model, g, li, steps=32)
        hit += bool(ok[int(np.argmax(att))]); chance += ok.mean(); n += 1
        if n >= max_mols:
            break
    return {"n_molecules": n, "top_atom_hit_rate": hit / max(n, 1), "chance_rate": chance / max(n, 1)}


with_label = lambda lab: [g for g in test_graphs if g.y[0, labels.index(lab)] > 0]
for desc, gs, test, lab in [
        ("S-molecules WITHOUT sulfur-type labels; 'alliaceous' score; top atom S", no_s_label, I.is_sulfur, "alliaceous"),
        ("fruity molecules containing S; 'fruity' score; top atom S", with_label("fruity"), I.is_sulfur, "fruity"),
        ("woody molecules; 'woody' score; top atom a heteroatom", with_label("woody"), is_hetero, "woody"),
        ("woody esters; 'woody' score; top atom in ester", with_label("woody"), I.in_ester, "woody")]:
    r = hits_any(gs, test, labels.index(lab)); r["control"] = desc; ctrl.append(r)
pd.DataFrame(ctrl).to_csv(f"{a.out}/attribution_controls.csv", index=False)
examples = {"alliaceous": "CC=CCSSCC=C", "fruity": "CCCCOC(C)=O", "garlic": "C=CCSSCC=C"}
for lab, s in examples.items():
    if lab in labels:
        g = D.build_graphs([s], np.zeros((1, len(labels)), np.float32))[0]
        I.draw_attribution(s, I.integrated_gradients(model, g, labels.index(lab)), f"{a.out}/attribution_examples/{lab}.png")
print("analysis written to", a.out)
