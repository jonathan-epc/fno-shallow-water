#!/bin/bash
#SBATCH --job-name=fno_telemac
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=100G
#SBATCH --time=48:00:00
#SBATCH --array=0-2
#SBATCH --output=slurm/logs/02_sim_%A_%a.out
#SBATCH --error=slurm/logs/02_sim_%A_%a.err

# One array task per bed morphology: BARS, NOISE, SLOPE.
# Each task runs WORKERS concurrent cases; each case uses NPROC MPI ranks.
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$PROJECT_ROOT"
mkdir -p slurm/logs src/telemac/res src/telemac/tmp_runs

BOTTOM_TYPES=("BARS" "NOISE" "SLOPE")
BOTTOM="${BOTTOM_TYPES[$SLURM_ARRAY_TASK_ID]}"
CPUS="${SLURM_CPUS_PER_TASK:-64}"
export PY="${PY:-python}"

module load telemac/9.0.0
export NPROC="${NPROC:-8}"
export WORKERS="${WORKERS:-$((CPUS / NPROC))}"
export OMPI_MCA_rmaps_base_oversubscribe=1
export OMP_NUM_THREADS=1

LIST="slurm/cas_list_${BOTTOM}_${SLURM_JOB_ID}.tmp"
"$PY" - "$BOTTOM" > "$LIST" <<'PY'
import os
import sys

import pandas as pd

bottom = sys.argv[1]
params = pd.read_csv("data/parameters.csv", dtype={"id": str})
for case_id in params.loc[params["BOTTOM"] == bottom, "id"]:
    cas = f"src/telemac/cas/{case_id}.cas"
    log = f"src/telemac/res/{case_id}.txt"
    slf = f"src/telemac/res/{case_id}.slf"
    done = (
        os.path.exists(slf)
        and os.path.exists(log)
        and "CORRECT END OF RUN" in open(log, errors="ignore").read()
    )
    if not done and os.path.exists(cas):
        print(cas)
PY

TOTAL=$(wc -l < "$LIST")
echo "=== TELEMAC-2D ${BOTTOM}: ${TOTAL} pending cases ==="
echo "Node: $(hostname)  CPUs: ${CPUS}  MPI ranks/case: ${NPROC}  workers: ${WORKERS}"
echo "Start: $(date)"

if [ "$TOTAL" -gt 0 ]; then
    if ! xargs -r -P "$WORKERS" -I{} env NPROC="$NPROC" bash "$PROJECT_ROOT/slurm/run_one_sim.sh" {} < "$LIST"; then
        echo "WARNING: some cases failed; continuing with available results."
    fi
fi

COMPLETED=0
while read -r cas; do
    [ -n "$cas" ] || continue
    id=$(basename "$cas" .cas)
    if [ -f "src/telemac/res/${id}.slf" ] \
        && grep -q "CORRECT END OF RUN" "src/telemac/res/${id}.txt" 2>/dev/null; then
        COMPLETED=$((COMPLETED + 1))
    fi
done < "$LIST"
FAILED=$((TOTAL - COMPLETED))
rm -f "$LIST"

echo "=== ${BOTTOM} finished: attempted=${TOTAL} completed=${COMPLETED} failed=${FAILED} ==="
echo "End: $(date)"
exit 0
