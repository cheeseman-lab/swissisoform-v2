#!/bin/bash
#SBATCH --job-name=swissiso_nextflow
#SBATCH --partition=20
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=7-00:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#
# Drive the annotation workflow (workflow/main.nf) from a small long-lived job;
# every step is submitted to Slurm by Nextflow. Run from the repo root:
#
#   sbatch scripts/slurm/run_workflow.sbatch <campaign> [nextflow args...]
#   sbatch scripts/slurm/run_workflow.sbatch full_catalog_20261201 --select all
#   sbatch scripts/slurm/run_workflow.sbatch ating_cheeseman_test --select 'preset cheeseman_test'
#   ... -resume                     continue this campaign (finished tasks are reused)
#   ... -resume --rerun structure   redo the listed steps and what follows them
#   ... --gpu_cache false           no shared GPU cache: compute every ESM-C, SAE and fold
#
# A campaign name is fresh per code/config/gene-set change (Execution Contract);
# -resume is only ever used within one campaign. Work files live under
# data/nextflow/<campaign>/ (delete after the merge); outputs land in
# data/output/<campaign>/ and data/output/<campaign>_shard_<k>/. With SWISSISO_DATA
# set, that directory stands in for data/ (reference, cache, output, nextflow).
set -euo pipefail
CAMPAIGN="${1:?usage: run_workflow.sbatch <campaign> [nextflow args...]}"
shift
cd "${SLURM_SUBMIT_DIR:-$PWD}"
eval "$(conda shell.bash hook)"
conda activate swissisoform-v2

DATA_DIR="$(realpath "${SWISSISO_DATA:-data}")"
RUN_DIR="${DATA_DIR}/nextflow/${CAMPAIGN}"
mkdir -p "$RUN_DIR"
export NXF_HOME="$PWD/.nextflow"
nextflow -log "$RUN_DIR/nextflow.log" run workflow/main.nf \
    -profile slurm \
    -work-dir "$RUN_DIR/work" \
    -with-trace "$RUN_DIR/trace.tsv" \
    -with-report "$RUN_DIR/report.html" \
    -with-timeline "$RUN_DIR/timeline.html" \
    -with-dag "$RUN_DIR/dag.html" \
    --campaign "$CAMPAIGN" \
    --data "$DATA_DIR" \
    "$@"
