#!/bin/bash
# build_spectra_library.sh DATASET: build a mass-spec library from a MassIVE deposit's raw files.
#
# For the libraries PepQueryDB does not ship, or cannot serve (its S3 bucket has a
# download limit and answers 403 once reached). One Slurm task per raw file downloads
# it, converts its MS2 spectra and deletes it; a last job merges the runs into
# data/reference/pepquery/spectra/DATASET/. Rerunning converts only the runs still
# missing. Needs a conda env `thermoraw` (bioconda thermorawfileparser=1.4.5).
#
# Usage:  bash scripts/setup/build_spectra_library.sh CCLE_proteome_MSV000085836
set -euo pipefail
# Truncated in the deposit itself: the Thermo reader cannot open it.
broken=20160124_alr_CompleteHumanProteome_K562_trypsin_HCD_fr6.raw
dataset=${1:?usage: build_spectra_library.sh DATASET}
case $dataset in
    CCLE_proteome_MSV000085836)
        url=ftp://massive-ftp.ucsd.edu/v03/MSV000085836/raw/raw/ keep='\.raw$' ;;
    Deep_6_human_cell_lines_MSV000086944)
        # Trypsin only, the enzyme of our digest; the embryonic stem cell runs name no enzyme.
        url=ftp://massive-ftp.ucsd.edu/v03/MSV000086944/raw/raw/ keep='(_trypsin.*|_HESC_SCX.*)\.raw$' ;;
    *) echo "unknown dataset: $dataset" >&2; exit 2 ;;
esac
root=$(cd "$(dirname "$0")/../.." && pwd)
data=${SWISSISO_DATA:-$root/data}
lib=$data/reference/pepquery/spectra/$dataset
work=$data/reference/pepquery/build/$dataset
[ -e "$lib" ] && { echo "$lib exists" >&2; exit 2; }
mkdir -p "$work/runs" "$work/logs"
curl -sS --ssl-reqd "$url" | awk '{print $NF, $5}' | grep -E "^[^ ]*$(echo "$keep" | sed 's/\$$//') " |
    grep -vF "$broken " | sort > "$work/files.txt"
n=$(wc -l < "$work/files.txt")
[ "$n" -gt 0 ] || { echo "no files match $keep at $url" >&2; exit 1; }
todo=$(awk '{print NR, $1}' "$work/files.txt" | while read -r i f; do
    [ -e "$work/runs/${f%.raw}.json" ] || echo "$i"; done | paste -sd,)

merge=(sbatch --parsable --job-name="${USER}_spectra_merge" --partition=20 --cpus-per-task=1 --mem=8G
    --time=1-0 --output="$work/logs/merge_%j.out")
if [ -n "$todo" ]; then
    # Eight at a time: each task is one download from MassIVE.
    convert=$(sbatch --parsable --job-name="${USER}_spectra_convert" --partition=20 --cpus-per-task=2 \
        --mem=16G --time=6:00:00 --array="$todo%8" --output="$work/logs/convert_%A_%a.out" <<EOF
#!/bin/bash
set -euo pipefail
read -r f size < <(sed -n "\${SLURM_ARRAY_TASK_ID}p" "$work/files.txt")
raw=$work/\$f
trap 'rm -f "\$raw"' EXIT
# MassIVE drops connections and refuses logins for a while when busy; -C - resumes the file.
for wait in 60 300 900 1800 0; do
    curl -sS --ssl-reqd -C - -o "\$raw" "$url\$f" && break
    sleep \$wait
done
[ "\$(stat -c %s "\$raw")" = "\$size" ] || { echo "\$f: incomplete download" >&2; exit 1; }
eval "\$(conda shell.bash hook)"
conda activate thermoraw
ThermoRawFileParser -i="\$raw" -s -f=0 -L=2 |
    python3 "$root/scripts/setup/index_spectra.py" convert --run "\${f%.raw}" --out "$work/runs"
EOF
    )
    merge+=(--dependency="afterok:$convert")
    echo "convert: job $convert ($(tr ',' '\n' <<< "$todo" | wc -l) of $n runs)"
fi
echo "merge: job $("${merge[@]}" --wrap "python3 $root/scripts/setup/index_spectra.py merge --runs $work/runs --out $lib --expected $n")"
