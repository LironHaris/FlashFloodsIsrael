#!/bin/bash
#SBATCH --job-name=inca_rain_preprocess
#SBATCH --output=/data42/hydrolab/lironha/FlashFloodsIsrael/runs/inca_rain_preprocess_%j.out
#SBATCH --error=/data42/hydrolab/lironha/FlashFloodsIsrael/runs/inca_rain_preprocess_%j.err
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=48:00:00

# Basin-average 10-min + hourly radar rain series (src/rain_INCA_preprocessing.py), on h2o.
# Works with or without Slurm (#SBATCH lines are plain comments for bash):
#   sbatch cluster/run_rain_INCA_preprocessing.sh [config] [product]
#   nohup bash cluster/run_rain_INCA_preprocessing.sh [config] [product] > runs/inca_rain.log 2>&1 &
# product: rainmaps | composite | inca_archive | all (default all). Run from /data42/hydrolab/lironha/FlashFloodsIsrael.
# Environment overrides: CONDA_ENV (conda env to activate; default: the python on PATH), CONDA_SH.

PROJECT_DIR="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$PROJECT_DIR" || exit 1
mkdir -p runs

# h2o has no Slurm and its default python (/opt/conda/envs/iacpy3_2025) already has every package needed.
# To use another conda env: CONDA_ENV=<name> bash cluster/run_rain_INCA_preprocessing.sh ...
if [ -n "$CONDA_ENV" ]; then
    source "${CONDA_SH:-/opt/conda/etc/profile.d/conda.sh}"
    conda activate "$CONDA_ENV" || exit 1
fi
echo "python: $(command -v python)"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
# GDAL (used by geopandas to read the shapefile) looks for proj.db in a folder that does not exist in the h2o
# env; point it at pyproj's own PROJ data (pyproj itself works and does the actual reprojection).
PROJ_DIR="$(python -c 'import pyproj; print(pyproj.datadir.get_data_dir())' 2>/dev/null)"
[ -n "$PROJ_DIR" ] && export PROJ_DATA="$PROJ_DIR" PROJ_LIB="$PROJ_DIR"

CONFIG_PATH="${1:-configs/model2/rain_INCA_preprocessing.yml}"
PRODUCT="${2:-all}"
echo "Host: $(hostname)  Project: $PROJECT_DIR  Config: $CONFIG_PATH  Product: $PRODUCT"
python src/rain_INCA_preprocessing.py --config "$CONFIG_PATH" --product "$PRODUCT"
