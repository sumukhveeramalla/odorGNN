# What does this molecule smell like?

Predicting odor descriptors from molecular structure. Fingerprint baselines vs. a GCN and a graph transformer, on scaffold splits, with an enantiomer case study.

## Headline results (3 scaffold splits, mean ± sd; full write-up in `results/REPORT.md`)

| Model | Test mean AUROC | Test macro-F1 |
|---|---|---|
| Random forest (Morgan) | 0.772 ± 0.008 | 0.167 ± 0.018 |
| MLP (Morgan) | 0.736 ± 0.010 | 0.151 ± 0.009 |
| GCN | 0.802 ± 0.003 | 0.182 ± 0.020 |
| Graph transformer (GraphGPS) | 0.805 ± 0.008 | 0.186 ± 0.008 |

On random (non-scaffold) splits: GCN 0.878 ± 0.008, random forest 0.860 ± 0.012 AUROC (`results/random_split/`).

- Both GNNs beat both fingerprint baselines on every split. GCN and the graph transformer are tied within noise.
- Adding a Jaccard contrastive term to GCN gives 0.808 ± 0.006, a small, unconfirmed gain. Focal loss gives 0.792, and the co-occurrence regulariser 0.776.
- Learnability depends on chemistry, not frequency (Spearman ρ = −0.13 with prevalence). Sulfur-family labels are easiest (AUROC ≈ 0.94–0.97); vague perceptual words such as sour, malty and ripe are hardest.
- Integrated gradients put the top atom on sulfur for 100 % of garlic/alliaceous/sulfurous test molecules, and on the ester group for fruity molecules (83–100 %). Controls show this is label-specific.
- Enantiomers: 2D graphs tie on every pair, as they must. Adding CIP R/S labels lets the models separate pairs, but they pick the right one only at chance (≈ 0.47–0.48; 95 % CIs include 0.5).

## Layout

```
odor_gnn.ipynb   self-contained notebook: all the code below inline, every experiment in paper order,
                 executed with outputs (quick mode ~2 min; RUN_FULL=True reruns everything);
                 section 12: predict_odor(smiles) gives the top descriptors for any molecule
odornet/
  features.py    SMILES -> PyG graph (atom/bond features; optional CIP R/S + E/Z), Morgan fp, conformers
  data.py        label loading/filtering, balanced Bemis-Murcko scaffold split
  models.py      FingerprintMLP, GNN('gcn' | 'gps'), SchNetOdor (optional 3D control)
  losses.py      class-weighted BCE (w_c ∝ 1/sqrt(freq)), focal, Jaccard-contrastive, co-occurrence regulariser
  metrics.py     mean AUROC over defined labels, macro-F1 with per-label thresholds tuned on validation
  train.py       training loop, early stopping on validation mean AUROC
  experiment.py  random forest + torch runners
  chirality.py   GoodScents-with-stereo loader, enantiomer pair finder, pair-ranking metric
  interpret.py   integrated gradients, chemistry checks, attribution drawings
scripts/
  download_data.py   fetch data into data/ (not bundled: check each source's licence)
  run_benchmark.py   fingerprints vs GNNs; also used for loss ablations (--loss/--contrastive/--cooc)
  run_chirality.py   enantiomer case study
  run_analysis.py    per-label table, embedding, odor-map neighbour test, held-out Keller 2016 probe,
                     attribution checks + controls
  make_figures.py    figures from the CSV outputs
```

## Reproduce

```bash
pip install -r requirements.txt
bash run_all.sh        # downloads the data, then runs every experiment in the paper (~1.5-2 h on 2 CPU cores)
```

`run_all.sh` lists each step and which table or figure it produces; every script can also be run alone (see its docstring). Seeds are fixed, and GCN runs reproduced bit-for-bit when re-run during development.

## Design decisions (and why)

- **Data.** 4,983 molecules × 138 descriptors (GoodScents + Leffingwell, merged by the OpenPOM reimplementation of Lee et al. 2023). Every label has ≥ 30 positives, so none is filtered at `--min-pos 20`. 83 % of labels occur in < 5 % of molecules.
- **Split.** Balanced scaffold split 80/10/10. The seed changes both the split and the initialisation. Three seeds; report mean ± sd. The 2,236 acyclic molecules (45 %) share the empty scaffold and always land in training, so test sets contain only ring-containing molecules with unseen scaffolds.
- **Undefined AUROC.** A label with no positives in a test split has no AUROC. It is left out of that split's mean (this happens for 9 labels in split 0, 2 in split 1 and 0 in split 2), and `n_labels_auroc_defined` records how many were averaged.
- **Macro-F1.** Thresholds are tuned per label on validation (grid 0.02–0.98), never on test. The mean covers labels with ≥ 1 test positive.
- **Model size.** GCN and graph transformer: 4 layers, hidden 96, mean‖max readout, 128-d embedding *z* (the "odor map"). Adam 1e-3, batch 64, ≤ 150 epochs, early stopping with patience 15 on validation mean AUROC.
- **Graph transformer.** GraphGPS layer: GINE message passing over bonds (uses bond features) plus 4-head global self-attention. GCN ignores bond features. This difference is part of the comparison.
- **Chirality.** The curated file's SMILES have no stereo. So the enantiomer study rebuilds a stereo-aware set from raw GoodScents (PubChem isomeric SMILES), maps descriptors onto the same 138 labels, and finds mirror-image pairs with different labels. All pair members go to the test set, along with every molecule sharing their constitution. Metric: for each (pair, label) where only one enantiomer has the label, is that one ranked higher? Ties score 0.5. A plain 2D graph *always* ties.
- **3D models.** `SchNetOdor` sees only interatomic distances, so it is mirror-invariant by construction: a reflected conformer gives bit-identical outputs. It is kept as optional code but not run.

## Known limitations

- Catalogue descriptors are incomplete: a missing label is not a confirmed negative.
- The stereo-aware training set has few chiral molecules (325 in the chirality training split), so the chirality result is a small-data case study, not a benchmark.
- 468 of the 478 Keller 2016 molecules are also in GoodScents/Leffingwell, so the perceptual probe uses only the 49 Keller molecules the model never trained or early-stopped on. It is small.
- Hyperparameters were set once, not tuned. Differences under ~0.01 AUROC are within seed noise.
- `make_figures.py` draws plain-matplotlib versions of the report figures; the figures in `results/figures/` were drawn from the same data with extra styling.
