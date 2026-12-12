#!/bin/bash
#SBATCH --job-name=fno_process
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=slurm/logs/03_process_%j.out
#SBATCH --error=slurm/logs/03_process_%j.err

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$PROJECT_ROOT"
mkdir -p slurm/logs

PY="${PY:-python}"
export PYTHONPATH="$PROJECT_ROOT/src"

echo "Start: $(date)"
"$PY" src/simulation_data_processor.py --generate_normalized
echo "End: $(date)"

"$PY" - <<'PY'
import os
import h5py
expected = []
for split in ("train_val", "test"):
    for bottom in ("BARS", "NOISE", "SLOPE"):
        expected.append(f"data/{split}_{bottom}.hdf5")
missing = [f for f in expected if not os.path.isfile(f)]
if missing:
    raise SystemExit(f"Missing HDF5 datasets: {missing}")
for f in expected:
    with h5py.File(f, "r") as h:
        n = len([k for k in h if k != "statistics"])
    print(f"{f}: {n} simulations")
PY

echo "Data processing OK"
