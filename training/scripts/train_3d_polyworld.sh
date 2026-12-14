#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

NUM_GPUS="${NUM_GPUS:-1}"
MASTER_PORT="${MASTER_PORT:-29504}"
JOB_ID="${JOB_ID:-manual}"

torchrun --nproc_per_node="${NUM_GPUS}" --master_port="${MASTER_PORT}" \
  training/train_3d_polyworld.py \
  --config_file training/configs/train_3d_polyworld_bonai.yaml \
  --job_name 3d_polyworld \
  --job_id "${JOB_ID}"
