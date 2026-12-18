# Odor prediction with graph neural networks: results

All numbers come from the CSVs in this folder. "Mean ± sd" is over 3 balanced scaffold splits (80/10/10; the seed changes both the split and the initialisation). Data: 4,983 molecules × 138 odor descriptors (GoodScents + Leffingwell, curated by OpenPOM). 83 % of labels occur in fewer than 5 % of molecules. Compute: 2 CPU cores, no GPU.

## 1. Fingerprints vs. graph models

| Model | Test mean AUROC | Test macro-F1 | Training time / run |
|---|---|---|---|
| Random forest (Morgan, 2048 bits) | 0.772 ± 0.008 | 0.167 ± 0.018 | not timed |
| MLP (Morgan) | 0.736 ± 0.010 | 0.151 ± 0.009 | 29 s |
| GCN | 0.802 ± 0.003 | 0.182 ± 0.020 | 78 s |
| Graph transformer (GraphGPS) | **0.805 ± 0.008** | **0.186 ± 0.008** | 322 s |

`benchmark/runs.csv`

![Benchmark](figures/benchmark.png)

Each point is one scaffold split's test score; the black tick is the mean. AUROC is averaged over labels with ≥ 1 positive and ≥ 1 negative in that test split (129, 136 and 138 labels for splits 0–2). Macro-F1 uses per-label thresholds tuned on validation.

**Reading:** both GNNs beat both fingerprint baselines on every split, by about 0.03 AUROC. The graph transformer and GCN cannot be told apart: GPS wins on 2 of 3 splits, the gap (0.004) is inside the seed-to-seed spread, and GPS costs about 4× more compute.

## 2. Loss ablations (GCN)

| Loss | Test mean AUROC |
|---|---|
| Class-weighted BCE (default) | 0.802 ± 0.003 |
| + Jaccard contrastive term (λ = 0.1) | **0.808 ± 0.006** |
| Focal loss (γ = 2) | 0.792 ± 0.005 |
| + label co-occurrence regulariser (λ = 1) | 0.776 ± 0.007 |

`ablation/runs.csv` (default row from `benchmark/runs.csv`)

![Loss ablation](figures/loss_ablation.png)

**Reading:** the contrastive term gives a small gain, about one sd, which would need more seeds to confirm. Focal loss is slightly worse. The co-occurrence regulariser clearly hurts at this weight (λ was not tuned).

## 3. Which smells are learnable?

![Per-label](figures/per_label.png)

Label AUROC is averaged over 3 splits and over the two GNNs (`analysis_gps/per_label_auroc_by_model.csv`). How common a label is barely predicts how learnable it is (Spearman ρ = −0.13). The easiest labels are ones with a clear structural cause: the sulfur family (sulfurous 0.97, garlic 0.96, onion 0.95, alliaceous 0.94, cabbage 0.94), plus popcorn, bergamot, violet, sandalwood and musk (all ≥ 0.93). The hardest are vague perceptual words: malty 0.53, grassy 0.59, ripe 0.59, sour 0.60, tea 0.60, aromatic 0.61. The GNNs beat the random forest by more than 0.1 AUROC on 17 labels; the reverse happens on 1. Caveat: rare labels have only a handful of test positives per split, so their individual AUROCs are noisy.

## 4. The embedding as an "odor map"

![UMAP](figures/odor_map_umap.png)

The 128-d embedding from the graph transformer (split 0) is reduced to 2D with UMAP. Sulfurous and fruity molecules form separate regions; woody and floral overlap; green and citrus are scattered. About 80 % of the plotted molecules were training molecules, so the picture partly shows what the model fit.

**Quantitative check on held-out molecules** (`analysis_gps/odor_map_neighbours.csv`): for each of the 499 test molecules of split 0, the mean Jaccard overlap between its label set and those of its 10 nearest test neighbours is:

| Neighbour space | Mean label Jaccard (± sem) |
|---|---|
| Graph-transformer embedding (cosine) | 0.177 ± 0.007 |
| GCN embedding (cosine) | 0.174 ± 0.006 |
| Morgan fingerprint (Tanimoto) | 0.149 ± 0.005 |
| Random neighbours | 0.051 ± 0.002 |

So in the learned map, neighbours share more descriptors than structural (fingerprint) neighbours do, on molecules the model never saw.

**External perceptual check, Keller & Vosshall 2016** (`keller_probe_heldout.csv` in `analysis_gcn/` and `analysis_gps/`). 468 of the 478 Keller molecules are also in GoodScents/Leffingwell, so the probe uses only the 49 that were in neither the training nor the validation part of split 0. A ridge regression on the frozen embedding, scored with repeated 5-fold CV (20 repeats), predicts mean pleasantness with r = 0.23 (GCN; range over repeats 0.09–0.40) and r = 0.18 (graph transformer; −0.09 to 0.39), against r = 0.10 for Morgan bits (−0.06 to 0.22). Intensity is not predictable from any of them (negative CV correlations, a known cross-validation artifact for a target with no signal). This is a weak, suggestive result on a small sample.

## 5. Attribution: does the model rediscover known chemistry?

Integrated gradients (zero baseline, 32–50 steps) on test molecules of split 0 (`analysis_gcn/` and `analysis_gps/`: `attribution.csv`, controls in `attribution_controls.csv`):

| Check | GCN | Graph transformer | Chance |
|---|---|---|---|
| Alliaceous molecules: top atom is sulfur (n = 8) | 100 % | 100 % | 16 % |
| Garlic molecules: top atom is sulfur (n = 11) | 100 % | 100 % | 26 % |
| Sulfurous molecules: top atom is sulfur (n = 44) | 100 % | 100 % | 20 % |
| Fruity molecules: top atom is in the ester group (n = 40) | 100 % | 83 % | 32 % |
| *Control:* fruity molecules containing S, "fruity" score: top atom is S (n = 18) | 0 % | 0 % | 10 % |
| *Control:* woody molecules, "woody" score: top atom is a heteroatom (n = 60) | 0 % | 0 % | 12 % |
| *Control:* woody esters, "woody" score: top atom in ester (n = 23) | 13 % | 30 % | 22 % |

**Reading:** the attributions are specific to the label, not a general preference for heteroatoms: sulfur drives the sulfur-type scores but never the fruity score, and ester atoms drive "fruity" but not "woody". One more control: in sulfur-containing molecules *not* labelled alliaceous, sulfur still drives the alliaceous score (48 of 48), so the model has learned "S → alliaceous" as a rule.

## 6. Enantiomers: can the model tell mirror images apart?

The curated dataset has no stereo information, so this study rebuilds a stereo-aware set from raw GoodScents: 4,319 molecules with PubChem isomeric SMILES, descriptors mapped to the same 138 labels. It contains 64 enantiomer pairs whose label sets differ (e.g. (R)-carvone "herbal, sweet" vs. (S)-carvone "spicy"). All 128 pair members, and any molecule sharing their constitution, are held out. Only 325 training molecules carry any stereo information. Score: over 243 (pair, label) cases where only one enantiomer has the label, the share where the model gives that enantiomer the higher probability (ties = 0.5).

![Chirality](figures/chirality.png)

| Model | Ranking accuracy | Pairs with different predictions |
|---|---|---|
| GCN, 2D graph | 0.500 (exact, every seed) | 0 % |
| GCN + R/S labels | 0.472 ± 0.014 | 100 % |
| Graph transformer, 2D | 0.500 (exact) | 0 % |
| Graph transformer + R/S | 0.479 ± 0.041 | 100 % |

`chirality/chirality_runs.csv`; pair-bootstrap 95 % intervals for GCN + R/S in `chirality_ci/chirality_runs.csv`: 0.39–0.52, 0.41–0.54, 0.43–0.54. All three include 0.5.

**Reading:** a 2D graph is blind to chirality by construction: identical inputs give identical predictions, so every case is a tie. Adding CIP R/S labels makes the models *separate* every enantiomer pair, but not in the right direction: accuracy is at chance. Two likely reasons:
- There is too little stereo training data.
- An R/S label is a naming rule based on substituent priorities, not a consistent geometric property, so "R" means different spatial arrangements in different molecules.

A 3D distance-based model (SchNet) would not help either: in a smoke test, mirroring a carvone conformer changed its output by exactly 0.0 (largest absolute difference), because distances are mirror-invariant. Fixing this needs signed geometric features (e.g. torsion-based models such as ChIRo) **and** more labelled stereo data.

## Limitations

- Catalogue descriptors are incomplete: a missing label is not a confirmed negative.
- Three seeds per configuration; differences under about 0.01 AUROC are within noise.
- Hyperparameters (hidden size 96, 4 layers, learning rate 1e-3, λ values) were set once, not tuned.
- The Keller check uses 49 molecules; the enantiomer study has 64 pairs and little stereo training data.
