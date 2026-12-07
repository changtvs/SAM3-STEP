#!/bin/bash
#SBATCH --job-name=sam3-step-seg-hf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --gres=gpu:1
#SBATCH --time=20:00:00
#SBATCH --output=logs_%x_%j.out
#SBATCH --error=logs_%x_%j.err

set -euo pipefail

# Zero-shot SAM3 baseline using default HuggingFace weights (requires `huggingface-cli login`)
DATASET="${DATASET:-kitti_step}"
DATA_ROOT="${DATA_ROOT:-./data/KITTI_STEP}"
IMAGES_ROOT="${IMAGES_ROOT:-${DATA_ROOT}/images}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./outputs/versioned_outputs/semantic-hf+c30+v1+cr0+f75}"
SEQUENCES="${SEQUENCES:-val}"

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
    --sequences ${SEQUENCES} \
    --prompt-confidence 0.30 \
    --min-fill-ratio 0.75 \
    --include-void
