#!/bin/bash
#SBATCH --job-name=sam3-step-tracking
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48GB
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=logs_%x_%j.out
#SBATCH --error=logs_%x_%j.err

set -euo pipefail

CONFIG_PATH="${CONFIG_PATH:-./configs/kitti_step_C_void_crowd.json}"

export PYTHONHASHSEED=0
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

if [[ -n "${CONDA_PREFIX:-}" ]]; then
    export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
fi

python -m step_by_step.experiments.run_tracking_experiments \
    --config "${CONFIG_PATH}"
