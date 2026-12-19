#!/bin/bash
set -euo pipefail

RUN_DIR="/root/autodl-tmp/carla-thesis/runs/a0_modern_formal_seed0"
mkdir -p "$RUN_DIR"
cd /root/autodl-tmp/carla-thesis/a0_modern

exec /root/autodl-tmp/carla-thesis/envs/py310-torch251-cu124/bin/python train_a0_modern.py \
  --project-root /root/autodl-tmp/carla-thesis/a0_modern \
  --town Town07 \
  --output-dir "$RUN_DIR" \
  --route-file /root/autodl-tmp/carla-thesis/a0_modern/reproduction/routes/route-cycles.json \
  --seed 0 \
  --total-timesteps 2200000 \
  --episodes-per-update 10 \
  --action-std-initial 0.20 \
  --action-std-after-switch 0.10 \
  --action-std-switch-timestep 1000000 \
  --checkpoint-frequency 100 \
  --route-start-replay-frequency 3 \
  --route-laps 3 \
  --progress-reward-scale 5.0 \
  --terminal-penalty 10.0 \
  > "$RUN_DIR/train.log" 2>&1
