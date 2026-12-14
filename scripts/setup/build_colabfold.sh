#!/bin/bash
# Build colabfold-cuda's C++/CUDA fold programs at the pinned commit, and fetch their weights.
#
# The colabfold-cuda fold backends (src/swissisoform/structure/colabfold.py) run these
# binaries. The commit, the source/binary directory, the weights directory and the
# models are read from the package, so the script and the backends cannot disagree:
#
#   data/reference/colabfold-cuda/colabfold-cuda@<rev7>/cf-{ef2,af3,af2}   the binaries
#   data/reference/colabfold-cuda/weights/                                 each model's weights
#
# Usage:
#   bash scripts/setup/build_colabfold.sh                 # cf-ef2, for A100, A6000, L40S (sm 80 86 89)
#   bash scripts/setup/build_colabfold.sh ef2 af3 af2     # the ports named (structure/cfmodels.py)
#   bash scripts/setup/build_colabfold.sh --archs="80"    # one architecture: a faster build
#   bash scripts/setup/build_colabfold.sh --skip-weights  # the binaries only
#
# NOTES
#  - The binary is compiled per GPU architecture. --archs names the compute
#    capabilities to build for (upstream build.sh: SASS for each, plus PTX of the
#    last for newer cards), so no GPU is needed to build. A binary built for one
#    card refuses another: rebuild with that card's capability added.
#  - The compile takes several minutes of CPU: run it through Slurm, e.g.
#      srun --partition=20 --cpus-per-task=8 --mem=16G --time=1:00:00 bash scripts/setup/build_colabfold.sh
#  - Build env `colabfold-cuda` (created here when absent): conda-forge CUDA 12.6
#    toolkit and g++ 13. The system g++ 9.4 cannot build it (the code needs
#    floating-point std::to_chars, GCC 11+), so the conda g++ goes first on PATH.
#  - The binary is linked with an rpath to the env's lib/, so it finds cuBLAS at
#    run time with no LD_LIBRARY_PATH and no env activated.
#  - Upstream build.sh writes its pid marker and log to /tmp; a patched copy
#    (build_local.sh) writes them to <source>/.build/ instead, and TMPDIR points
#    there for nvcc's intermediates. At run time a program itself stages each batch
#    line's features in /dev/shm (node RAM, removed when the batch exits).
#  - Do not rebuild while a fold job is using a binary.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

ARCHS="80 86 89" FETCH_WEIGHTS=1 PORTS=()
for a in "$@"; do
  case "$a" in
    --archs=?*)     ARCHS="${a#--archs=}" ;;
    --skip-weights) FETCH_WEIGHTS=0 ;;
    -h|--help)      sed -n '2,33p' "$0"; exit 0 ;;
    ef2|af3|af2)    PORTS+=("$a") ;;
    *) echo "unknown arg: $a" >&2; exit 1 ;;
  esac
done

eval "$(conda shell.bash hook)"
# conda's activate scripts read unset variables, so set -u stays off around them.
set +u
conda activate swissisoform-v2
set -u
[[ ${#PORTS[@]} -gt 0 ]] || PORTS=(ef2)
{ read -r REV; read -r SRC; read -r WEIGHTS; read -r MODELS; } < <(python - "${PORTS[@]}" <<'PY'
import sys

from swissisoform.structure import colabfold

models = [m.weights or name for name, m in colabfold.MODELS.items() if m.port in sys.argv[1:]]
print(colabfold.REVISION, colabfold.SOURCE_DIR, colabfold.WEIGHTS_DIR, " ".join(models), sep="\n")
PY
)
echo ">> colabfold-cuda @ $REV -> $SRC (ports: ${PORTS[*]}; archs: $ARCHS)"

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

( cd "$SRC" && bash build_local.sh "${PORTS[@]}" --archs="$ARCHS" --cuda-home="$CONDA_PREFIX" \
    --rpath="$CONDA_PREFIX/lib" ) || { tail -40 "$BUILD/build.log" >&2; exit 1; }
for port in "${PORTS[@]}"; do
  echo ">> built $SRC/cf-$port ($(cut -d' ' -f1 "$SRC/cf-$port.arch"))"
done

if [[ $FETCH_WEIGHTS -eq 1 ]]; then
  mkdir -p "$WEIGHTS"
  echo ">> fetching weights into $WEIGHTS: $MODELS"
  # shellcheck disable=SC2086  # one argument per model
  "$SRC/cpp/featurise/fetch-weights" --weights-dir="$WEIGHTS" $MODELS
fi
echo "Done. Fold with: python -m swissisoform.structure.cli <fasta> --backend <model>"
