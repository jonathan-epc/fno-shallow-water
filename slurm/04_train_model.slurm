#!/bin/bash
#SBATCH --job-name=fno_train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:a6000:1
#SBATCH --time=72:00:00
#SBATCH --array=0-2
#SBATCH --output=slurm/logs/04_train_%A_%a.out
#SBATCH --error=slurm/logs/04_train_%A_%a.err

# One GPU task per morphology (4 cases each): BARS, SLOPE, NOISE.
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$PROJECT_ROOT"
mkdir -p slurm/logs checkpoints studies

PY="${PY:-python}"
export PYTHONPATH="$PROJECT_ROOT/src"
EPOCHS="${EPOCHS:-400}"
DEVICE="${DEVICE:-cuda}"

GEOM_KEYS=("BARS" "SLOPE" "NOISE")
GEOM="${GEOM_KEYS[$SLURM_ARRAY_TASK_ID]}"
case "$GEOM" in
    BARS)  CASES=(ddb idb dab iab) ;;
    SLOPE) CASES=(dds ids das ias) ;;
    NOISE) CASES=(ddn idn dan ian) ;;
    *) echo "Unknown geometry ${GEOM}"; exit 1 ;;
esac

echo "=== FNO training ${GEOM}: ${CASES[*]} ==="
echo "Node: $(hostname)  GPU: ${CUDA_VISIBLE_DEVICES:-default}  epochs: ${EPOCHS}"
echo "Start: $(date)"
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

"$PY" src/ML/scripts/train_model.py \
    --cases "${CASES[@]}" \
    --epochs "$EPOCHS" \
    --device "$DEVICE"

echo "End: $(date)"
