"""Fingerprints vs GNNs on scaffold splits.

Example:
    python scripts/run_benchmark.py --data data/curated_GS_LF_merged_4983.csv \
        --models rf fp_mlp gcn gps --seeds 0 1 2 --out results/benchmark
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from odornet import data as D  # noqa: E402
from odornet import experiment as E  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--models", nargs="+", default=["rf", "fp_mlp", "gcn", "gps"])
p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
p.add_argument("--split", choices=["scaffold", "random"], default="scaffold")
p.add_argument("--loss", choices=["wbce", "focal"], default="wbce")
p.add_argument("--contrastive", type=float, default=0.0)
p.add_argument("--cooc", type=float, default=0.0)
p.add_argument("--chiral", action="store_true", help="add CIP R/S, E/Z features (needs stereo SMILES)")
p.add_argument("--min-pos", type=int, default=20)
p.add_argument("--epochs", type=int, default=100)
p.add_argument("--patience", type=int, default=15)
p.add_argument("--hidden", type=int, default=96)
p.add_argument("--tag", default="", help="suffix for run names, e.g. an ablation label")
p.add_argument("--threads", type=int, default=0)
p.add_argument("--out", default="results/benchmark")
a = p.parse_args()
if a.threads:
    torch.set_num_threads(a.threads)

smiles, Y, labels = D.load_labels(a.data, min_pos=a.min_pos)
graphs = D.build_graphs(smiles, Y, chiral=a.chiral, fingerprints=True)
os.makedirs(a.out, exist_ok=True)
runs_csv, pl_csv = f"{a.out}/runs.csv", f"{a.out}/per_label.csv"
rows = pd.read_csv(runs_csv).to_dict("records") if os.path.exists(runs_csv) else []
per_label = pd.read_csv(pl_csv).to_dict("records") if os.path.exists(pl_csv) else []
done = {(r["run"], r["seed"]) for r in rows}
for seed in a.seeds:
    idx = D.scaffold_split(smiles, seed=seed) if a.split == "scaffold" else D.random_split(len(smiles), seed=seed)
    for m in a.models:
        run = m + (f"_{a.tag}" if a.tag else "")
        if (run, seed) in done:
            print(f"skip {run} seed {seed} (already in {runs_csv})")
            continue
        print(f"== {run} seed {seed}", flush=True)
        if m == "rf":
            res, p_te, z_te, _ = E.run_rf(graphs, idx, seed=seed)
        else:
            kw = {} if m == "fp_mlp" else {"hidden": a.hidden}
            res, p_te, z_te, model = E.run_torch(m, graphs, idx, seed=seed, chiral=a.chiral, loss=a.loss,
                                                 contrastive=a.contrastive, cooc=a.cooc, epochs=a.epochs,
                                                 patience=a.patience, verbose=True, **kw)
            torch.save(model.state_dict(), f"{a.out}/{run}_seed{seed}.pt")
        np.savez_compressed(f"{a.out}/{run}_seed{seed}_test.npz", idx_test=idx[2], p_test=p_te,
                            **({"z_test": z_te} if z_te is not None else {}))
        m = run
        res.update(run=run, model=m, seed=seed, split=a.split, loss=a.loss, contrastive=a.contrastive, cooc=a.cooc)
        rows.append(res)
        print(json.dumps(res), flush=True)
        for lab, auc in E.per_label_table(Y[idx[2]], p_te, labels).items():
            per_label.append({"model": m, "seed": seed, "label": lab, "test_auroc": auc,
                              "n_test_pos": int(Y[idx[2], labels.index(lab)].sum())})
        pd.DataFrame(rows).to_csv(f"{a.out}/runs.csv", index=False)
        pd.DataFrame(per_label).to_csv(f"{a.out}/per_label.csv", index=False)

df = pd.DataFrame(rows)
summary = df.groupby("model")[["test_auroc", "test_macro_f1"]].agg(["mean", "std"]).round(4)
print(summary)
summary.to_csv(f"{a.out}/summary.csv")
