# 3D-PolyWorld

This package includes inference and training code, configuration files, tests and five BONAI sample crops. See [training instructions](training/README.md) for the full dataset layout.

## Contents

```text
configs/                 Inference configuration with relative paths
checkpoints/             Instructions for supplying model weights
data/                    Minimal dataset readers for the demo
metrics/                 Lightweight graph collection/evaluation helpers
models/                  Model definitions needed for inference
sample_data/             Five BONAI sample crops and a small COCO annotation file
scripts/run_inference.py Inference entry point
scripts/run_demo.sh      One-command demo launcher
utils/                   Sinkhorn and graph utility functions
training/                Training scripts and configurations
```

## Environment

Install the Python dependencies listed in `requirements.txt`. The model uses
PyTorch, PyTorch Geometric, and `torch-scatter`; install versions compatible
with your CUDA and PyTorch build. A CUDA GPU is recommended. CPU inference is
not optimized and may be slow.

## Checkpoints

Place these four files in `checkpoints/` before running inference.

- `roof_detector.pth`
- `foot_detector.pth`
- `roof_prior.pth`
- `3d_polyworld.pth`

## Run the Demo

From the release root:

```bash
bash scripts/run_demo.sh
```

or explicitly:

```bash
python scripts/run_inference.py \
  --config configs/inference_3d_polyworld.yaml \
  --checkpoint checkpoints/3d_polyworld.pth \
  --device cuda:0 \
  --output outputs/demo_predictions.json \
  --vis_dir outputs/vis
```

The script writes:

- `outputs/demo_predictions.json`: predicted roof points, footprint points,
  roof edges, side pairs, footprint edges, and a small metric summary.
- `outputs/vis/*.png`: visualization overlays. Roof edges are green,
  side edges are yellow/cyan, and footprint edges are orange/blue.

## Prediction Format

Each prediction record contains:

```json
{
  "file_name": "sample.png",
  "roof_points": [[y, x], "..."],
  "foot_points": [[y, x], "..."],
  "roof_edge_indices": [[i, j], "..."],
  "side_pairs": [[roof_i, foot_j], "..."],
  "foot_edge_indices": [[i, j], "..."],
  "roof_edges": [[[y1, x1], [y2, x2]], "..."],
  "side_edges": [[[roof_y, roof_x], [foot_y, foot_x]], "..."],
  "foot_edges": [[[y1, x1], [y2, x2]], "..."]
}
```

## Notes

By default, `run_inference.py` uses `model.predict(data)`, which does not use
ground-truth candidate alignment. For debugging against the training-style
forward path, add:

```bash
--use_gt_aligned_candidates
```
