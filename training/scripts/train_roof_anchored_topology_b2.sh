#!/bin/bash
#SBATCH --job-name=roof-topology-b2-m2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=7-00:00:00
#SBATCH --output=roof-topology-b2-m2-%j.out
#SBATCH --error=roof-topology-b2-m2-%j.err

# Slurm 提交：sbatch training/scripts/train_roof_anchored_topology_b2.sh
# 单卡：CUDA_VISIBLE_DEVICES=0 bash training/scripts/train_roof_anchored_topology_b2.sh
# 多卡：CUDA_VISIBLE_DEVICES=0,1 NUM_GPUS=2 bash training/scripts/train_roof_anchored_topology_b2.sh
# 查看命令（不检查数据、不启动训练）：bash training/scripts/train_roof_anchored_topology_b2.sh --dry-run
# 继续 B2 训练：CHECKPOINT=./checkpoints/checkpoint_epoch_15.pth bash training/scripts/train_roof_anchored_topology_b2.sh
set -euo pipefail

# Slurm 执行的是 spool 中的脚本副本，不能从 BASH_SOURCE 推断工程目录。
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1

PYTHON_BIN="${PYTHON_BIN:-python}"
NUM_GPUS="${NUM_GPUS:-4}"
MASTER_PORT="${MASTER_PORT:-29513}"
JOB_ID="${JOB_ID:-${SLURM_JOB_ID:-b2_m2}}"
CONFIG_FILE="${CONFIG_FILE:-training/configs/train_roof_anchored_topology_bonai_b2.yaml}"
CHECKPOINT="${CHECKPOINT:-}"
START_EPOCH="${START_EPOCH:-}"
DRY_RUN=0

if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
  shift
fi
if (( $# != 0 )); then
  printf 'Usage: %s [--dry-run]\nConfigure with CONFIG_FILE, NUM_GPUS, MASTER_PORT, JOB_ID, PYTHON_BIN, CHECKPOINT, START_EPOCH.\n' "$0" >&2
  exit 2
fi
if [[ ! "${NUM_GPUS}" =~ ^[1-9][0-9]*$ ]]; then
  printf 'NUM_GPUS must be a positive integer.\n' >&2
  exit 2
fi

# 所有配置内的相对路径相对于 release 根目录，与训练脚本一致。
"${PYTHON_BIN}" - "${CONFIG_FILE}" "${CHECKPOINT}" "${DRY_RUN}" <<'PY'
from pathlib import Path
import sys
import yaml

config_path, checkpoint, dry_run = sys.argv[1:]
with open(config_path, encoding="utf-8") as handle:
    config = yaml.safe_load(handle)
gnn = config["model"]["gnn"]
if gnn.get("implementation") != "circular_harmonics_b2" or gnn["graph_transformer_params"].get("mmax") != 2:
    raise SystemExit("This launcher requires implementation=circular_harmonics_b2 and mmax=2.")
if dry_run == "1":
    print("B2 M=2 config parsed; dry run skips data/checkpoint/GPU checks.")
    raise SystemExit(0)
required = [config["data"]["train_data"], config["data"]["val_data"]]
for name in ("backbone", "backbone2"):
    backbone = config["model"][name]
    if backbone.get("is_load_pretrained", False):
        required.append(backbone["pretrained_model_path"])
if config["model"].get("load_pretrained", False):
    required.append(config["model"]["pretrained_model_path"])
if checkpoint:
    required.append(checkpoint)
missing = [str(path) for path in dict.fromkeys(required) if not Path(path).is_file()]
images = Path(config["data"].get("cache_path", "./datasets/bonai")) / "512images"
if not images.is_dir():
    missing.append(str(images) + "/")
if missing:
    raise SystemExit("Missing training inputs; update config paths or supply the dataset/checkpoint:\n  " + "\n  ".join(missing))
PY

COMMAND=(
  "${PYTHON_BIN}" -m torch.distributed.run
  --nnodes=1 --nproc_per_node="${NUM_GPUS}" --master_port="${MASTER_PORT}"
  training/train_roof_anchored_topology.py
  --config_file "${CONFIG_FILE}" --job_id "${JOB_ID}"
)
if [[ -n "${CHECKPOINT}" ]]; then
  COMMAND+=(--checkpoint "${CHECKPOINT}")
fi
if [[ -n "${START_EPOCH}" ]]; then
  COMMAND+=(--start_epoch "${START_EPOCH}")
fi
printf 'Project: %s\nLaunch: ' "${PROJECT_ROOT}"
printf '%q ' "${COMMAND[@]}"
printf '\n'
if (( DRY_RUN )); then
  exit 0
fi
exec "${COMMAND[@]}"
