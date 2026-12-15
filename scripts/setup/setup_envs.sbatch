#!/bin/bash
#SBATCH --job-name=swissiso_envsetup
#SBATCH --partition=20
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0-02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Build the GPU conda environment from the pyproject extras via the tracked
# builder scripts/setup/create_envs.sh:
#   swissisoform-v2-esm   (.[esm])  — esm 3.5: ESM-C 6B embed + SAE
# The fold models are binaries: scripts/setup/build_colabfold.sh.
#
# Usage:  mkdir -p logs; sbatch scripts/setup/setup_envs.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

echo "[$(date -u +%FT%TZ)] building swissisoform-v2-esm from pyproject extras"
bash scripts/setup/create_envs.sh --esm

echo "[$(date -u +%FT%TZ)] env setup done: swissisoform-v2-esm (ESM-C, SAE) ready."
