#!/bin/bash
#SBATCH --job-name=inca_rain_preprocess
#SBATCH --output=/home/lironha/FlashFloodsIsrael/runs/inca_rain_preprocess_%j.out
#SBATCH --error=/home/lironha/FlashFloodsIsrael/runs/inca_rain_preprocess_%j.err
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=48:00:00

# Basin-average 10-min + hourly radar rain series (src/rain_INCA_preprocessing.py), on h2o.
# Works with or without Slurm (#SBATCH lines are plain comments for bash):
#   sbatch cluster/run_rain_INCA_preprocessing.sh [config] [product]
#   nohup bash cluster/run_rain_INCA_preprocessing.sh [config] [product] > runs/inca_rain.log 2>&1 &
# product: rainmaps | composite | all (default all). Run from /home/lironha/FlashFloodsIsrael.
# Environment overrides: CONDA_ENV (default flashfloods), CONDA_SH (path to conda.sh).

PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$PROJECT_DIR" || exit 1
mkdir -p runs

CONDA_SH="${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
if [ -f "$CONDA_SH" ]; then
    source "$CONDA_SH"
    conda activate "${CONDA_ENV:-flashfloods}" || exit 1
else
    echo "conda.sh not found at $CONDA_SH - using the python on PATH: $(command -v python)"
fi

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1

CONFIG_PATH="${1:-configs/model2/rain_INCA_preprocessing.yml}"
PRODUCT="${2:-all}"
echo "Host: $(hostname)  Project: $PROJECT_DIR  Config: $CONFIG_PATH  Product: $PRODUCT"
python src/rain_INCA_preprocessing.py --config "$CONFIG_PATH" --product "$PRODUCT"
