#!/usr/bin/env bash
set -e
cd /root/autodl-tmp/carla-thesis/a0_modern
/root/autodl-tmp/carla-thesis/envs/py310-torch251-cu124/bin/python train_a0_modern.py \
  --project-root /root/autodl-tmp/carla-thesis/a0_modern \
  --output-dir /root/autodl-tmp/carla-thesis/runs/a_adaptive_kl_seed0_v2 \
  --route-file /root/autodl-tmp/carla-thesis/a0_modern/reproduction/routes/route-cycles.json \
  --town Town07 \
  --seed 0 \
  --total-timesteps 450000 \
  --episode-length 200000 \
  --episodes-per-update 10 \
  --action-std-initial 0.2 \
  --action-std-after-switch 0.1 \
  --action-std-switch-timestep 1000000 \
  --route-laps 3 \
  --progress-reward-scale 5.0 \
  --checkpoint-frequency 100 \
  --terminal-penalty 10.0 \
  --max-simulation-seconds 900.0 \
  --route-start-replay-frequency 3 \
  --enable-adaptive-kl \
  --beta-kl 0.5 \
  --lambda-curv 2.0 \
  --initial-policy /root/autodl-tmp/carla-thesis/runs/a_adaptive_kl_seed0_v2/bc_initial_policy.pt \
  --expert-policy-path /root/autodl-tmp/carla-thesis/runs/a_adaptive_kl_seed0_v2/bc_reference_policy.pt \
  > /root/autodl-tmp/carla-thesis/runs/a_adaptive_kl_seed0_v2/train.log 2>&1
echo $? > /root/autodl-tmp/carla-thesis/runs/a_adaptive_kl_seed0_v2/exit-code.txt
