#!/bin/bash
# Reproducibly create the SwissIsoform v2 conda environments from pyproject extras.
#
# One tracked builder for every env. Each env is a fresh conda env + editable
# install of the matching extra:
#
#   base -> swissisoform-v2       .[dev]    CPU annotation pipeline + tests
#   esm  -> swissisoform-v2-esm   .[esm]    the GPU stack (esm 3.5: ESM-C 6B embed +
#                                           LLR, its SAE, ESMFold2-Fast); torch from
#                                           the cu126 index
#   fold -> swissisoform-v2-fold  .[fold]   Boltz-2 / Chai-1 structure backends
#
# Usage:
#   bash scripts/setup/create_envs.sh                 # base + esm + fold
#   bash scripts/setup/create_envs.sh --esm           # just the GPU stack
#   bash scripts/setup/create_envs.sh --esm --rebuild # remove + recreate it cleanly
#
# NOTES
#  - Installing is fine on a login node: nothing compiles (no GPU needed to install).
#  - Do NOT --rebuild an env while a job is using it: a changed kernel or library
#    shifts the residual stream the SAE reads, so swapping mid-run makes SAE
#    features inconsistent across chunks. Build/rebuild between runs.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

# Keep the package caches off /home, which is quota'd (~48 GB) and small.
#
# miniforge3 itself was symlinked to /lab in July, so the *envs* were already
# safe -- but uv does not install into the env prefix directly. It downloads and
# unpacks each wheel into its own cache first, then links across, so the staging
# area was still on /home. A vLLM resolve (multi-GB of CUDA wheels) is what
# finally hit the wall:
#
#   failed to create directory `/home/ating/.cache/uv/.tmp*/nvidia_cuda_nvrtc-*`:
#   Disk quota exceeded (os error 122)
#
# Same reasoning as the GPU sbatches pinning HF_HOME to $PWD/.torch_cache/hf.
# Override either variable to relocate.
: "${UV_CACHE_DIR:=${ROOT}/.cache/uv}"
: "${PIP_CACHE_DIR:=${ROOT}/.cache/pip}"
export UV_CACHE_DIR PIP_CACHE_DIR
mkdir -p "$UV_CACHE_DIR" "$PIP_CACHE_DIR"
echo ">> package caches: UV_CACHE_DIR=$UV_CACHE_DIR"

DO_BASE=0 DO_FOLD=0 DO_ESM=0 DO_JUDGE=0 REBUILD=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --base)    DO_BASE=1 ;;
    --fold)    DO_FOLD=1 ;;
    --esm)     DO_ESM=1 ;;
    --judge)   DO_JUDGE=1 ;;
    --rebuild) REBUILD=1 ;;
    -h|--help) sed -n '2,21p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 1 ;;
  esac
  shift
done
# No env flag -> build the three pipeline envs. `--judge` has to count as a flag
# here, or asking for the judge alone silently rebuilds all three as well.
if [[ $DO_BASE -eq 0 && $DO_FOLD -eq 0 && $DO_ESM -eq 0 && $DO_JUDGE -eq 0 ]]; then
  DO_BASE=1; DO_ESM=1; DO_FOLD=1
fi

eval "$(conda shell.bash hook)"

# Create (or update) one env from a pyproject extra. --rebuild forces a clean
# recreate; otherwise an existing env is updated in place.
make_env() {
  local name="$1" extra="$2"
  if conda env list | grep -qE "^${name}[[:space:]]"; then
    if [[ $REBUILD -eq 1 ]]; then
      echo ">> [$name] exists — removing for a clean rebuild"
      conda env remove -n "$name" -y
    else
      echo ">> [$name] exists — updating editable install (.[$extra]); --rebuild for clean"
      conda activate "$name"
      uv pip install -e ".[$extra]"
      return
    fi
  fi
  echo ">> [$name] creating from .[$extra]"
  conda create -n "$name" -c conda-forge python=3.12 uv pip -y
  conda activate "$name"
  if [[ "$extra" == "esm" ]]; then
    # A cu126 build: the default PyPI torch is cu13x, which the GPU nodes'
    # CUDA 12.6 driver cannot initialise.
    uv pip install --index-url https://download.pytorch.org/whl/cu126 "torch==2.12.1"
  fi
  uv pip install -e ".[$extra]"
}

[[ $DO_BASE -eq 1 ]] && make_env swissisoform-v2      dev
[[ $DO_FOLD -eq 1 ]] && make_env swissisoform-v2-fold fold
[[ $DO_ESM  -eq 1 ]] && make_env swissisoform-v2-esm  esm
# Deliberately absent from the no-flag default: vLLM is only needed to serve
# the Prometheus judge, and nothing in the annotation pipeline imports it.
[[ $DO_JUDGE -eq 1 ]] && make_env swissisoform-v2-judge judge

# Sanity: torch version and the GPU stack each GPU env can import.
for e in swissisoform-v2-esm swissisoform-v2-fold; do
  conda env list | grep -qE "^${e}[[:space:]]" || continue
  echo "== $e =="
  conda activate "$e"
  python - <<'PY'
import importlib
try:
    import torch
    print("  torch:", torch.__version__, "cuda:", torch.version.cuda)
except Exception as exc:  # noqa: BLE001
    print("  torch: NOT importable —", exc)
for m in ("esm.models.esmc", "esm.models.esmfold2", "boltz", "chai_lab"):
    try:
        importlib.import_module(m)
        print(f"  {m}: OK")
    except Exception:
        print(f"  {m}: not installed")
PY
done
echo "Done."
