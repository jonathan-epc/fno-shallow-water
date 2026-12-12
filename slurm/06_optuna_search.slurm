#!/bin/bash
#SBATCH --job-name=fno_optuna
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:a6000:1
#SBATCH --array=0-11
#SBATCH --output=slurm/logs/06_optuna_%A_%a.out
#SBATCH --error=slurm/logs/06_optuna_%A_%a.err

# Stage 2: one Optuna study per case. Array tasks serialize on the single GPU.
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$PROJECT_ROOT"
mkdir -p slurm/logs studies src/ML/core/best_hyperparameters

PY="${PY:-python}"
export PYTHONPATH="$PROJECT_ROOT/src"
export PYTHONUNBUFFERED=1
TRIALS="${TRIALS:-30}"
EPOCHS="${EPOCHS:-300}"
DEVICE="${DEVICE:-cuda}"

CASES=(ddb idb dab iab dds ids das ias ddn idn dan ian)
KEY="${CASES[$SLURM_ARRAY_TASK_ID]}"

echo "=== Stage 2 Optuna: ${KEY} (${TRIALS} trials, ${EPOCHS} epochs) ==="
echo "Node: $(hostname)  GPU: ${CUDA_VISIBLE_DEVICES:-default}"
echo "Start: $(date)"
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

"$PY" src/ML/scripts/run_hyperparameter_search.py \
    --cases "$KEY" \
    --trials "$TRIALS" \
    --epochs "$EPOCHS" \
    --device "$DEVICE"

shopt -s nullglob
BEST_FILES=(studies/Study-${KEY^^}-*/best_params.json)
if (( ${#BEST_FILES[@]} > 0 )); then
    cp "${BEST_FILES[0]}" "src/ML/core/best_hyperparameters/${KEY}.json"
    echo "Saved best params to src/ML/core/best_hyperparameters/${KEY}.json"
else
    echo "WARNING: no best_params.json found for ${KEY}" >&2
fi

echo "End: $(date)"
