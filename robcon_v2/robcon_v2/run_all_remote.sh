#!/usr/bin/env bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_DISABLE_XET=1

echo "=== 1. Verify Environment & Unit Tests ==="
python -m pytest robcon_v2/tests -v

echo "=== 2. Stream Priority-1 Datasets (500 eval each + 200 COCO train) ==="
python -m robcon_v2.run_pipeline \
  --mode prepare_data \
  --datasets COCO NoCaps Flickr30k Winoground \
  --max_samples 500 \
  --train_samples 200 \
  --out_dir robcon_v2_outputs/full_run

echo "=== 3. Run Full Stages 1 -> 2/3 -> 4 -> 5 + Plots (8GB VRAM NF4) ==="
python -m robcon_v2.run_pipeline \
  --mode full \
  --hardware gpu_8gb \
  --manifest robcon_v2_outputs/full_run/manifest.json \
  --out_dir robcon_v2_outputs/full_run \
  --models BACON LLaVA-1.5-7B BLIP-2 InstructBLIP BLIP \
  --attacks FGSM PGD-20 CoA-100 \
  --eps_sweep 1 2 4 8 16 \
  --epochs 3

echo "=== Completed Full ROBCON v2 Experiment Suite ==="
