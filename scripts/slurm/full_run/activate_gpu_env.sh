#!/bin/bash
# Activate the first conda env that can actually run a GPU workload.
#
# Sourced by the GPU scripts. Probes for the modules the workload imports rather
# than trusting an env's name or existence: an env that exists but lacks the deps
# would otherwise be activated and fail later, or differently per node. Fails
# loudly when no candidate satisfies them.
#
# Usage:  activate_gpu_env <label> <env1,env2,...> <module> [module...]

activate_gpu_env() {
    local label="$1" candidates="$2"
    shift 2
    local mods=("$@") env
    for env in ${candidates//,/ }; do
        conda activate "$env" 2>/dev/null || continue
        if python - "${mods[@]}" <<'PY'
import importlib.util, sys


def available(name):
    # find_spec raises rather than returning None when a PARENT package is
    # absent (no `transformers` at all, vs. no `transformers.models.esmc`).
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


sys.exit(0 if all(available(m) for m in sys.argv[1:]) else 1)
PY
        then
            echo "[$(date -u +%FT%TZ)] $label: using conda env $env"
            return 0
        fi
        echo "[$(date -u +%FT%TZ)] $label: $env cannot import ${mods[*]} — trying next" >&2
    done
    {
        echo "ERROR: no conda env can run the $label workload."
        echo "  tried:    ${candidates//,/ }"
        echo "  requires: ${mods[*]}"
        echo "  build the GPU envs first:  sbatch scripts/setup/setup_envs.sbatch"
    } >&2
    exit 1
}
