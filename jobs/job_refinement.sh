#!/bin/bash
#SBATCH --job-name=sam3-step-refine
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20GB
#SBATCH --time=10:00:00
#SBATCH --output=logs_%x_%j.out
#SBATCH --error=logs_%x_%j.err

set -euo pipefail

DATASET="${DATASET:-kitti_step}"
DATA_ROOT="${DATA_ROOT:-./data/KITTI_STEP}"
IMAGES_ROOT="${IMAGES_ROOT:-${DATA_ROOT}/images}"
INPUT_ROOT="${INPUT_ROOT:-./outputs/sam3_step/03_mid_term}"
OVERSEG_ROOT="${OVERSEG_ROOT:-./outputs/versioned_outputs/oversegmentation-hhts+s-1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./outputs/sam3_step/04_refined}"
MIN_COVERAGE="${MIN_COVERAGE:-0.55}"
SEQUENCES="${SEQUENCES:-val}"

export PYTHONHASHSEED=0
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

if [[ -n "${CONDA_PREFIX:-}" ]]; then
    export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi

python scripts/run_refinement.py \
    --dataset "${DATASET}" \
    --dataset-root "${DATA_ROOT}" \
    --input-root "${INPUT_ROOT}" \
    --images-root "${IMAGES_ROOT}" \
    --oversegmentation-root "${OVERSEG_ROOT}" \
    --output-root "${OUTPUT_ROOT}" \
    --sequences ${SEQUENCES} \
    --min-coverage "${MIN_COVERAGE}"
