#!/bin/bash
# Build cf-ef2 (colabfold-cuda's C++/CUDA ESMFold2) at the pinned commit, and fetch its weights.
#
# The structure backend `cfef2` (src/swissisoform/structure/cfef2.py) runs this binary.
# The commit, the source/binary directory and the weights directory are read from
# that module, so the script and the backend cannot disagree:
#
#   data/reference/colabfold-cuda/colabfold-cuda@<rev7>/cf-ef2   the binary
#   data/reference/colabfold-cuda/weights/                       ESMFold2-Fast + ESM-C 6B (~7 GB)
#
# Usage:
#   bash scripts/setup/build_cf_ef2.sh                    # A100, A6000, L40S (sm 80 86 89)
#   bash scripts/setup/build_cf_ef2.sh --archs="80"       # one architecture: a faster build
#   bash scripts/setup/build_cf_ef2.sh --skip-weights     # the binary only
#
# NOTES
#  - The binary is compiled per GPU architecture. --archs names the compute
#    capabilities to build for (upstream build.sh: SASS for each, plus PTX of the
#    last for newer cards), so no GPU is needed to build. A binary built for one
#    card refuses another: rebuild with that card's capability added.
#  - The compile takes several minutes of CPU: run it through Slurm, e.g.
#      srun --partition=20 --cpus-per-task=8 --mem=16G --time=1:00:00 bash scripts/setup/build_cf_ef2.sh
#  - Build env `colabfold-cuda` (created here when absent): conda-forge CUDA 12.6
#    toolkit and g++ 13. The system g++ 9.4 cannot build it (the code needs
#    floating-point std::to_chars, GCC 11+), so the conda g++ goes first on PATH.
#  - The binary is linked with an rpath to the env's lib/, so it finds cuBLAS at
#    run time with no LD_LIBRARY_PATH and no env activated.
#  - Upstream build.sh writes its pid marker and log to /tmp; a patched copy
#    (build_local.sh) writes them to <source>/.build/ instead, and TMPDIR points
#    there for nvcc's intermediates. At run time cf-ef2 itself stages each batch
#    line's features in /dev/shm (node RAM, removed when the batch exits).
#  - Do not rebuild while a fold job is using the binary.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

ARCHS="80 86 89" FETCH_WEIGHTS=1
for a in "$@"; do
  case "$a" in
    --archs=?*)     ARCHS="${a#--archs=}" ;;
    --skip-weights) FETCH_WEIGHTS=0 ;;
    -h|--help)      sed -n '2,32p' "$0"; exit 0 ;;
    *) echo "unknown arg: $a" >&2; exit 1 ;;
  esac
done

eval "$(conda shell.bash hook)"
# conda's activate scripts read unset variables, so set -u stays off around them.
set +u
conda activate swissisoform-v2
set -u
{ read -r REV; read -r SRC; read -r WEIGHTS; read -r MODEL; } < <(python - <<'PY'
from swissisoform.structure import cfef2
print(cfef2.REVISION, cfef2.SOURCE_DIR, cfef2.WEIGHTS_DIR, cfef2.MODEL, sep="\n")
PY
)
echo ">> colabfold-cuda @ $REV -> $SRC (archs: $ARCHS)"

if [[ ! -d "$SRC" ]]; then
  mkdir -p "$(dirname "$SRC")"
  rm -rf "$SRC.partial"
  git clone https://github.com/sokrypton/colabfold-cuda.git "$SRC.partial"
  git -C "$SRC.partial" checkout --quiet "$REV"
  git -C "$SRC.partial" submodule update --init   # cpp/ is sokrypton/colabfold-cpp
  mv "$SRC.partial" "$SRC"
fi
HEAD="$(git -C "$SRC" rev-parse HEAD)"
if [[ "$HEAD" != "$REV" ]]; then
  echo "ERROR: $SRC is at $HEAD, not the pinned $REV; remove it to re-clone." >&2
  exit 1
fi

set +u
if ! conda env list | grep -E "^colabfold-cuda[[:space:]]" >/dev/null; then
  echo ">> creating build env colabfold-cuda"
  conda create -n colabfold-cuda -c conda-forge -y cuda-version=12.6 cuda-nvcc \
    cuda-cudart-dev libcublas-dev cuda-cupti-dev "gxx_linux-64=13"
fi
conda activate colabfold-cuda
set -u

BUILD="$SRC/.build"
mkdir -p "$BUILD/bin"
export TMPDIR="$BUILD"
ln -sfn "$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++" "$BUILD/bin/g++"
ln -sfn "$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc" "$BUILD/bin/gcc"
export PATH="$BUILD/bin:$PATH"
echo ">> $(g++ --version | head -1); $(nvcc --version | tail -1)"

LOG_LINE='marker=/tmp/localfold-cuda-build log=/tmp/localfold-cuda-build.log'
if ! grep -qxF "$LOG_LINE" "$SRC/build.sh"; then
  echo "ERROR: build.sh no longer has the /tmp log line this script patches: $LOG_LINE" >&2
  exit 1
fi
sed "s#^${LOG_LINE}\$#marker=$BUILD/build.pid log=$BUILD/build.log#" "$SRC/build.sh" > "$SRC/build_local.sh"

( cd "$SRC" && bash build_local.sh ef2 --archs="$ARCHS" --cuda-home="$CONDA_PREFIX" \
    --rpath="$CONDA_PREFIX/lib" ) || { tail -40 "$BUILD/build.log" >&2; exit 1; }
echo ">> built $SRC/cf-ef2 ($(cut -d' ' -f1 "$SRC/cf-ef2.arch"))"

if [[ $FETCH_WEIGHTS -eq 1 ]]; then
  mkdir -p "$WEIGHTS"
  echo ">> fetching $MODEL weights into $WEIGHTS"
  "$SRC/cpp/featurise/fetch-weights" --weights-dir="$WEIGHTS" "$MODEL"
fi
echo "Done. Fold with: python -m swissisoform.structure.cli <fasta> --backend cfef2"
