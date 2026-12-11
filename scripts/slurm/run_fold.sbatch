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

# Precompute ESMFold2 (default), cf-ef2 (ESMFold2-Fast in C++/CUDA), Boltz-2 or
# Chai-1 structures for a FASTA of proteins. Caches per-protein under
# data/cache/structure/<backend dir>/<hash>/{model.cif, confidence.json, metrics.json}.
#
# Usage:
#   sbatch scripts/slurm/run_fold.sbatch <fasta_path> [esmfold2|cfef2|boltz|chai]
# Defaults: data/cache/proteins.fa, backend=esmfold2.

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-.}"

eval "$(conda shell.bash hook)"
# ESMFold2 runs in the esm 3.5 GPU env (create_envs.sh --esm); cf-ef2 is a binary
# (scripts/setup/build_cf_ef2.sh) driven from the CPU env; Boltz-2 / Chai-1 keep
# the -fold env.
source scripts/slurm/activate_gpu_env.sh
if [[ "${2:-esmfold2}" == "esmfold2" ]]; then
    activate_gpu_env fold swissisoform-v2-esm esm.models.esmfold2
elif [[ "${2:-}" == "cfef2" ]]; then
    activate_gpu_env fold swissisoform-v2 biotite
else
    activate_gpu_env fold swissisoform-v2-fold boltz
fi

FASTA="${1:-data/cache/proteins.fa}"
BACKEND="${2:-esmfold2}"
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
