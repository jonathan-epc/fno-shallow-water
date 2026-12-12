#!/bin/bash
#SBATCH --job-name=fno_baseline
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:a6000:1
#SBATCH --output=slurm/logs/05_baseline_%j.out
#SBATCH --error=slurm/logs/05_baseline_%j.err

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$PROJECT_ROOT"
mkdir -p slurm/logs checkpoints studies

PY="${PY:-python}"
export PYTHONPATH="$PROJECT_ROOT/src"
export PYTHONUNBUFFERED=1
EPOCHS="${EPOCHS:-300}"
DEVICE="${DEVICE:-cuda}"

echo "=== Stage 1 baseline training: all 12 cases (batch_size=16, epochs=${EPOCHS}) ==="
echo "Node: $(hostname)  GPU: ${CUDA_VISIBLE_DEVICES:-default}  epochs: ${EPOCHS}"
echo "Start: $(date)"
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

"$PY" src/ML/scripts/train_model.py \
    --all \
    --epochs "$EPOCHS" \
    --device "$DEVICE"

echo "End: $(date)"
