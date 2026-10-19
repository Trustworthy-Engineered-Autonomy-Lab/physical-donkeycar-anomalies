#!/bin/bash
#SBATCH --job-name=donkey-aggregate
#SBATCH --output=logs/donkey-aggregate-%j.out
#SBATCH --error=logs/donkey-aggregate-%j.err
#SBATCH --partition=hwgui
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2gb
#SBATCH --time=00:10:00

set -euo pipefail
PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "$0")" && pwd)}"
CONDA_ENV="${CONDA_ENV:-/blue/iruchkin/kellenjohn/.conda/envs/anomalies}"
cd "${PROJECT_DIR}"
module load conda
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"
python3.11 scripts/aggregate_updated_trials.py --output-root updated_trials
