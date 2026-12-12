#!/bin/bash
#SBATCH --job-name=fno_inputs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/logs/01_inputs_%j.out
#SBATCH --error=slurm/logs/01_inputs_%j.err

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$PROJECT_ROOT"
mkdir -p slurm/logs data/backups

PY="${PY:-python}"
export PYTHONPATH="$PROJECT_ROOT/src"

# Preserve the previous partial run before the requested --clean.
TS=$(date +%Y%m%d_%H%M%S)
BK="$PROJECT_ROOT/data/backups/pre_clean_$TS"
mkdir -p "$BK/res"
echo "Backing up previous artifacts to $BK"
[ -f data/parameters.csv ] && cp data/parameters.csv "$BK/"
for f in data/train_val_*.hdf5 data/normalized_train_val_*.hdf5 data/test_*.hdf5; do
    [ -e "$f" ] && mv "$f" "$BK/"
done
shopt -s nullglob
mv src/telemac/res/*.slf src/telemac/res/*.txt "$BK/res/" 2>/dev/null || true
shopt -u nullglob
rm -rf src/telemac/tmp_runs/*

echo "=== Generating 13,200 inputs (train_val LHS + test random) ==="
echo "Start: $(date)"
"$PY" src/telemac/input_generator.py \
    --mode new \
    --sample_size 4000 \
    --overwrite \
    --pipeline \
    --clean
echo "End: $(date)"

CAS_COUNT=$(find src/telemac/cas -maxdepth 1 -name '*.cas' | wc -l)
GEO_COUNT=$(find src/telemac/geo -maxdepth 1 -name '*.slf' | wc -l)
PARAM_ROWS=$(( $(wc -l < data/parameters.csv) - 1 ))
echo "cas=$CAS_COUNT geo=$GEO_COUNT parameters=$PARAM_ROWS"
if [ "$CAS_COUNT" -ne 13200 ] || [ "$PARAM_ROWS" -ne 13200 ]; then
    echo "ERROR: expected 13200 cases/parameters"
    exit 1
fi
echo "Input generation OK"
