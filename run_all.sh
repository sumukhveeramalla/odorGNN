#!/usr/bin/env bash
# Reproduce every experiment in the paper. About 1.5-2 hours on 2 CPU cores; no GPU needed.
# Usage:  bash run_all.sh            (writes to results/)
set -euo pipefail
cd "$(dirname "$0")"
D=data/curated_GS_LF_merged_4983.csv
RAW=data/raw
R=results
COMMON="--epochs 150 --patience 15"

python scripts/download_data.py

# 1. Fingerprints vs GNNs on 3 scaffold splits (Table 2, top)
python scripts/run_benchmark.py --data $D --models rf fp_mlp gcn gps --seeds 0 1 2 $COMMON --out $R/benchmark

# 2. Random-split reference (Table 2, "Random AUROC")
python scripts/run_benchmark.py --data $D --models rf gcn --seeds 0 1 2 --split random $COMMON --out $R/random_split

# 3. Loss ablations on GCN (Table 2, bottom)
python scripts/run_benchmark.py --data $D --models gcn --seeds 0 1 2 $COMMON --loss focal       --tag focal       --out $R/ablation
python scripts/run_benchmark.py --data $D --models gcn --seeds 0 1 2 $COMMON --contrastive 0.1  --tag contrastive --out $R/ablation
python scripts/run_benchmark.py --data $D --models gcn --seeds 0 1 2 $COMMON --cooc 1.0         --tag cooc        --out $R/ablation

# 4. Enantiomer case study (Fig. 3), with pair-bootstrap 95% intervals
python scripts/run_chirality.py --cache $RAW --vocab $D --seeds 0 1 2 --models gcn_2d gcn_cip gps_2d gps_cip --out $R/chirality

# 5. Per-label table, odor-map neighbour test, Keller probe, attribution + controls (Fig. 1-2, Table 3)
python scripts/run_analysis.py --data $D --raw $RAW --bench $R/benchmark --model gps --seed 0 --out $R/analysis_gps
python scripts/run_analysis.py --data $D --raw $RAW --bench $R/benchmark --model gcn --seed 0 --out $R/analysis_gcn

# 6. Plain-matplotlib versions of the figures
python scripts/make_figures.py --bench $R/benchmark --chirality $R/chirality --analysis $R/analysis_gps --out $R/figures_plain

echo "done: results in $R/"
