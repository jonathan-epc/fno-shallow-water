#!/bin/bash
#SBATCH --job-name=fno_generate_inputs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/logs/01_generate_inputs_%j.out
#SBATCH --error=slurm/logs/01_generate_inputs_%j.err

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$PROJECT_ROOT"

mkdir -p slurm/logs

echo "=== Paso 1: Cargar modulos ==="
module load python/3.12.8

echo "=== Paso 2: Crear entorno virtual ==="
echo "Python: $(which python3) - $(python3 --version)"
rm -rf .venv
python3 -m venv .venv
source .venv/bin/activate
echo "Venv Python: $(which python) - $(python --version)"

echo "=== Paso 3: Instalar dependencias ==="
# Primero actualizar pip e instalar setuptools
pip install --upgrade pip setuptools wheel

# Instalar dependencias de scientific computing
pip install "numpy>=1.26,<2.0" pandas scipy scikit-learn h5py xarray
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install optuna joblib sqlalchemy matplotlib seaborn
pip install ipykernel ipython ipywidgets tqdm pyyaml loguru pydantic
pip install black==24.10.0 ruff==0.14.9 pre-commit pytest pytest-mock
pip install configmypy==0.2.0 GitPython==3.1.43 wandb==0.18.7
pip install tensorly==0.9.0 tensorly-torch==0.5.0 xarray-selafin torcheval
pip install git+https://github.com/NeuralOperator/neuraloperator.git@a9e63cbc859e7c5f01d82c4c1510b801f0211590
pip install fastapi uvicorn python-multipart

# Instalar el proyecto en modo editable
pip install -e .

echo "=== Paso 4: Generar archivos de entrada ==="
mkdir -p data src/telemac/cas src/telemac/res
echo "Inicio: $(date)"
python src/telemac/input_generator.py \
    --mode new \
    --sample_size 4000 \
    --overwrite \
    --pipeline
echo "Fin: $(date)"

echo "=== Paso 5: Verificar resultados ==="
CAS_COUNT=$(ls src/telemac/cas/*.cas 2>/dev/null | wc -l)
echo "Archivos .cas generados: ${CAS_COUNT}"
if [ -f "data/parameters.csv" ]; then
    PARAM_LINES=$(wc -l < data/parameters.csv)
    echo "Lineas en parameters.csv: ${PARAM_LINES}"
fi

echo "=== Completado ==="
