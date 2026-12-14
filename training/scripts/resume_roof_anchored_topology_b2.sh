#!/bin/bash
#SBATCH --job-name=roof-b2-resume
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=7-00:00:00
#SBATCH --output=roof-topology-b2-m2-%j.out
#SBATCH --error=roof-topology-b2-m2-%j.err

# sbatch training/scripts/resume_roof_anchored_topology_b2.sh
# best_val_loss.pth contains weights only; optimizer/scheduler restart.
set -euo pipefail
export PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
export CHECKPOINT="${CHECKPOINT:-./checkpoints/best_val_loss.pth}"
export START_EPOCH="${START_EPOCH:-}"
export JOB_ID="${JOB_ID:-${SLURM_JOB_ID:-b2_resume}}"
exec bash "${PROJECT_ROOT}/training/scripts/train_roof_anchored_topology_b2.sh" "$@"
