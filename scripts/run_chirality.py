"""Enantiomer case study on GoodScents with stereo kept.

Example:
    python scripts/run_chirality.py --cache data/raw --vocab data/curated_GS_LF_merged_4983.csv \
        --seeds 0 1 2 3 4 --out results/chirality
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from odornet import chirality as CH  # noqa: E402
from odornet import data as D  # noqa: E402
from odornet import experiment as E  # noqa: E402
from odornet.train import predict  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--cache", required=True, help="folder with pyrfume goodscents_{molecules,stimuli,behavior}.csv")
p.add_argument("--vocab", required=True, help="curated merged CSV; its label columns define the vocabulary")
p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
p.add_argument("--models", nargs="+", default=["gcn_2d", "gcn_cip", "gps_2d", "gps_cip"])
p.add_argument("--out", default="results/chirality")
a = p.parse_args()

vocab = [c for c in pd.read_csv(a.vocab, nrows=1).columns if c not in ("nonStereoSMILES", "descriptors")]
df, Y = CH.load_goodscents_stereo(a.cache, vocab)
pairs = CH.find_pairs(df)
pairs = [pq for pq in pairs if (Y[pq[0]] != Y[pq[1]]).any()]
print(f"{len(df)} molecules, {len(pairs)} enantiomer pairs with differing labels")
smiles = df.iso.tolist()
sets = {"plain": D.build_graphs(smiles, Y, chiral=False),
        "cip": D.build_graphs(smiles, Y, chiral=True)}
if "schnet" in a.models:
    sets["geom"] = D.build_graphs(smiles, Y, chiral=False, geometry=True)
spec = {"gcn_2d": ("gcn", "plain", False), "gcn_cip": ("gcn", "cip", True),
        "gps_2d": ("gps", "plain", False), "gps_cip": ("gps", "cip", True),
        "schnet": ("schnet", "geom", False)}  # schnet: optional 3D negative control, not run by default
os.makedirs(a.out, exist_ok=True)
rows = []
for seed in a.seeds:
    idx = CH.pair_split(df, pairs, seed=seed)
    row_of = {i: r for r, i in enumerate(idx[2])}
    for name in a.models:
        arch, gset, chiral = spec[name]
        res, p_te, _, model = E.run_torch(arch, sets[gset], idx, seed=seed, chiral=chiral)
        sc, frac_diff = CH.pair_ranking_accuracy(p_te, Y, pairs, row_of)
        pid, lid = CH.pair_ranking_accuracy.last_detail
        lo, hi = CH.pair_bootstrap_ci(sc, pid)
        np.savez_compressed(f"{a.out}/{name}_seed{seed}_cases.npz", score=sc, pair_id=pid, label_id=lid,
                            p_test=p_te, idx_test=idx[2])
        rows.append({"model": name, "seed": seed, "pair_rank_acc": sc.mean(), "ci95_lo": lo, "ci95_hi": hi,
                     "n_pair_labels": len(sc), "n_pairs": len(pairs),
                     "frac_pairs_pred_differ": frac_diff, "test_auroc_pairs": res["test_auroc"]})
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(f"{a.out}/chirality_runs.csv", index=False)
print(pd.DataFrame(rows).groupby("model")[["pair_rank_acc", "frac_pairs_pred_differ"]].agg(["mean", "std"]))
