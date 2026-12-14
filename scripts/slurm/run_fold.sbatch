#!/bin/bash
#SBATCH --job-name=swissiso_fold
#SBATCH --partition=nvidia-A6000-20
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Fold a FASTA of proteins with a colabfold-cuda model (structure/cfmodels.py:
# ef2-fast, boltz2, chai1, protenix2, af2). Caches per-protein under
# data/cache/structure/<backend dir>/<hash>/{model.cif, confidence.json, metrics.json}.
#
# Usage:
#   sbatch scripts/slurm/run_fold.sbatch <fasta_path> [model]
# Defaults: data/cache/proteins.fa, model=ef2-fast.

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-.}"

eval "$(conda shell.bash hook)"
# The models are binaries (scripts/setup/build_colabfold.sh) driven from the CPU env.
source scripts/slurm/activate_gpu_env.sh
activate_gpu_env fold swissisoform-v2 biotite

FASTA="${1:-data/cache/proteins.fa}"
BACKEND="${2:-ef2-fast}"
if [[ ! -f "$FASTA" ]]; then
    echo "FASTA not found: $FASTA  (run: python scripts/run.py <mode> --emit-fasta)" >&2
    exit 1
fi

# Cache torch/HF weights inside the repo (HOME quota is small on shared HPC).
export TORCH_HOME="$PWD/.torch_cache"
export HF_HOME="$PWD/.torch_cache/hf"
export XDG_CACHE_HOME="$PWD/.torch_cache/xdg"
mkdir -p "$TORCH_HOME" "$HF_HOME" "$XDG_CACHE_HOME"

python -m swissisoform.structure.cli "$FASTA" --backend "$BACKEND"
