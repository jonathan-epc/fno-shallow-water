#!/bin/bash
# run_one_sim.sh - Run one TELEMAC-2D case through the shared status-aware runner.
# Usage: NPROC=8 ./run_one_sim.sh /abs/path/to/case.cas
set -uo pipefail

if [ $# -ne 1 ]; then
    echo "Usage: $0 <cas_file_path>"
    exit 2
fi

CAS_FILE="$1"
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-python3}"
export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export NPROC="${NPROC:-1}"
export TELEMAC_TIMEOUT="${TELEMAC_TIMEOUT:-2400}"

exec "$PY" -m telemac.modules.simulation_runner --cas "$CAS_FILE"
