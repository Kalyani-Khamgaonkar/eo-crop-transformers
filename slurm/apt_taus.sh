#!/bin/bash
# APT thresholds for the temporal-group entropy experiment, one CPU job.
# Taus come from the TRAIN split of each fold run only (val and test are never read).
#   sbatch slurm/apt_taus.sh                 # fold run I, 20% subset
#   sbatch slurm/apt_taus.sh "I II III IV V" 1.0   # every official run, full data (for 5-fold)
#SBATCH --job-name=eo-apt-taus
#SBATCH --partition=itc-cpu,main-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source slurm/env.sh

RUNS=${1:-I}
FRAC=${2:-0.2}
BUDGET=${3:-2144}              # tokens per sample, = apt_b2144 (patch 4 budget)
for R in $RUNS; do
  for M in "pooled 6 mean" "perband 6 mean" "perband 6 max"; do
    set -- $M
    echo "=== run $R  spectral $1  tgroups $2  tagg $3"
    python scripts/apt_stats.py --fold-run "$R" --fraction "$FRAC" --budget "$BUDGET" \
        --spectral "$1" --tgroups "$2" --tagg "$3" | tail -3
  done
done
