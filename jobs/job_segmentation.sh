#!/bin/bash
#SBATCH --job-name=sam3-step-seg
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24GB
#SBATCH --gres=gpu:1
#SBATCH --time=15:00:00
#SBATCH --output=logs_%x_%j.out
#SBATCH --error=logs_%x_%j.err

set -euo pipefail

# Configure dataset (`kitti_step` or `vipseg`), checkpoint, and paths via environment variables
DATASET="${DATASET:-kitti_step}"
DATA_ROOT="${DATA_ROOT:-./data/KITTI_STEP}"
IMAGES_ROOT="${IMAGES_ROOT:-${DATA_ROOT}/images}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./outputs/versioned_outputs/semantic-C+c15+v0+cr0+f65}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-./checkpoints/sam3_kitti_step_C.pt}"
SEQUENCES="${SEQUENCES:-val}"
PROMPT_CONFIDENCE="${PROMPT_CONFIDENCE:-0.15}"
MIN_FILL_RATIO="${MIN_FILL_RATIO:-0.65}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

export PYTHONHASHSEED=0
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

if [[ -n "${CONDA_PREFIX:-}" ]]; then
    export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi

python scripts/run_segmentation.py \
    --dataset "${DATASET}" \
    --dataset-root "${DATA_ROOT}" \
    --images-root "${IMAGES_ROOT}" \
    --output-root "${OUTPUT_ROOT}" \
    --checkpoint "${CHECKPOINT_PATH}" \
    --sequences ${SEQUENCES} \
    --prompt-confidence "${PROMPT_CONFIDENCE}" \
    --min-fill-ratio "${MIN_FILL_RATIO}" \
    ${EXTRA_ARGS}
