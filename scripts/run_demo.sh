#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

python scripts/run_inference.py \
  --config configs/inference_3d_polyworld.yaml \
  --checkpoint checkpoints/3d_polyworld.pth \
  --device cuda:0 \
  --output outputs/demo_predictions.json \
  --vis_dir outputs/vis
