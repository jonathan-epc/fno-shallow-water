#!/bin/bash
#SBATCH --job-name=fno_telemac_sims
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --array=0-2
#SBATCH --output=slurm/logs/02_sim_%A_%a.out
#SBATCH --error=slurm/logs/02_sim_%A_%a.err

set -uo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$PROJECT_ROOT"

mkdir -p slurm/logs

# Mapear task ID a tipo de fondo
BOTTOM_TYPES=("BARS" "NOISE" "SLOPE")
BOTTOM="${BOTTOM_TYPES[$SLURM_ARRAY_TASK_ID]}"

echo "=== Simulaciones TELEMAC-2D: Fondo=${BOTTOM} ==="
echo "Nodo: $(hostname)"
echo "CPUs asignadas: ${SLURM_CPUS_PER_TASK}"
echo "Inicio: $(date)"

# Cargar modulos
module load python/3.12.8
module load telemac/9.0.0

# Activar entorno virtual
source "${PROJECT_ROOT}/.venv/bin/activate"

# Listar archivos .cas para este tipo de fondo
CAS_DIR="${PROJECT_ROOT}/src/telemac/cas"
PARAMS_FILE="${PROJECT_ROOT}/data/parameters.csv"
RES_DIR="${PROJECT_ROOT}/src/telemac/res"

# Obtener IDs del tipo de fondo desde parameters.csv
# parameters.csv tiene columna BOTTOM, indices son los case_ids
IDS=$(awk -F',' -v bottom="$BOTTOM" 'NR==1{for(i=1;i<=NF;i++)if($i=="BOTTOM")col=i; next} $col==bottom{print $1}' "$PARAMS_FILE")

if [ -z "$IDS" ]; then
    echo "ERROR: No se encontraron cases para fondo=${BOTTOM}"
    exit 1
fi

TOTAL=$(echo "$IDS" | wc -l)
echo "Total simulaciones para ${BOTTOM}: ${TOTAL}"

# Crear lista de archivos .cas existentes
CAS_LIST="${PROJECT_ROOT}/slurm/cas_list_${BOTTOM}.tmp"
> "$CAS_LIST"
for ID in $IDS; do
    CAS_FILE="${CAS_DIR}/${ID}.cas"
    if [ -f "$CAS_FILE" ]; then
        echo "$CAS_FILE" >> "$CAS_LIST"
    fi
done

ACTUAL=$(wc -l < "$CAS_LIST")
echo "Archivos .cas encontrados: ${ACTUAL}"

if [ "$ACTUAL" -eq 0 ]; then
    echo "ERROR: No se encontraron archivos .cas para ${BOTTOM}"
    exit 1
fi

# Ejecutar en paralelo con xargs -P
# Cada proceso usa 1 CPU para telemac2d.py --ncsize=1
NPROC=32
echo "Procesos paralelos: ${NPROC}"

cat "$CAS_LIST" | xargs -P "$NPROC" -I {} bash "${PROJECT_ROOT}/slurm/run_one_sim.sh" {}

echo "=== Finalizado: ${BOTTOM} ==="
echo "Fin: $(date)"

# Limpiar archivo temporal
rm -f "$CAS_LIST"

# Resumen
DONE=$(ls "${RES_DIR}/"*.txt 2>/dev/null | wc -l)
echo "Total archivos resultado en res/: ${DONE}"
