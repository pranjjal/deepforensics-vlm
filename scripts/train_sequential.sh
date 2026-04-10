#!/usr/bin/env bash
# ============================================================
# Sequential Continual Training Script
# ============================================================
# Trains DeepForensics-VLM across all 5 tasks sequentially.
# Usage: bash scripts/train_sequential.sh
# ============================================================

set -e

echo "========================================================"
echo " DeepForensics-VLM | Continual Training"
echo "========================================================"

# Optional: set CUDA device
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

# Optional: WandB
export WANDB_PROJECT="${WANDB_PROJECT:-deepforensics-vlm}"

# Run training
python -m src.train_continual \
    --config configs/model.yaml \
    --train_config configs/training.yaml \
    --data_config configs/data.yaml \
    --output_dir outputs/continual_run_$(date +%Y%m%d_%H%M%S) \
    "$@"

echo ""
echo "Training complete! Check outputs/ for checkpoints and metrics."
