#!/bin/bash
set -e
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4

PROJECT_ROOT=/root/autodl-tmp/carla-thesis/a0_modern
PY=/root/autodl-tmp/carla-thesis/envs/py310-torch251-cu124/bin/python
G2_CKPT=/root/autodl-tmp/carla-thesis/runs/g2_bc_to_ppo_seed0_432747_v1/best.pt
A_CKPT=/root/autodl-tmp/carla-thesis/runs/a_adaptive_kl_seed0_v2/best.pt
ROUTE=/root/autodl-tmp/carla-thesis/a0_modern/reproduction/routes/route-cycles.json

# 1. Branch B Full on G2 (Dual-Stream + Clamp)
echo "=== Starting Branch B Full on G2 ==="
mkdir -p /root/autodl-tmp/carla-thesis/runs/eval_branch_b_g2
$PY -u /root/autodl-tmp/carla-thesis/a0_modern/evaluate_a0_modern.py \
  --project-root $PROJECT_ROOT \
  --town Town07 \
  --checkpoint $G2_CKPT \
  --route-file $ROUTE \
  --output-json /root/autodl-tmp/carla-thesis/runs/eval_branch_b_g2/eval_results.json \
  --episodes 10 \
  --seed-start 1000 \
  --episode-length 7500 \
  --enable-dual-stream \
  --arbitration-gain 1.5 \
  --max-arbitration-alpha 0.8 \
  --enable-guardrail-clamp > /root/autodl-tmp/carla-thesis/runs/eval_branch_b_g2/eval.log 2>&1
echo "=== Finished Branch B Full on G2 ==="

# 2. Branch B Ablation 1 (No Clamp, Dual-Stream only)
echo "=== Starting Branch B No-Clamp on G2 ==="
mkdir -p /root/autodl-tmp/carla-thesis/runs/eval_branch_b_g2_no_clamp
$PY -u /root/autodl-tmp/carla-thesis/a0_modern/evaluate_a0_modern.py \
  --project-root $PROJECT_ROOT \
  --town Town07 \
  --checkpoint $G2_CKPT \
  --route-file $ROUTE \
  --output-json /root/autodl-tmp/carla-thesis/runs/eval_branch_b_g2_no_clamp/eval_results.json \
  --episodes 10 \
  --seed-start 1000 \
  --episode-length 7500 \
  --enable-dual-stream \
  --arbitration-gain 1.5 \
  --max-arbitration-alpha 0.8 \
  --disable-guardrail-clamp > /root/autodl-tmp/carla-thesis/runs/eval_branch_b_g2_no_clamp/eval.log 2>&1
echo "=== Finished Branch B No-Clamp on G2 ==="

# 3. Branch B Ablation 2 (Clamp only, No Dual-Stream)
echo "=== Starting Branch B Clamp-Only on G2 ==="
mkdir -p /root/autodl-tmp/carla-thesis/runs/eval_branch_b_g2_clamp_only
$PY -u /root/autodl-tmp/carla-thesis/a0_modern/evaluate_a0_modern.py \
  --project-root $PROJECT_ROOT \
  --town Town07 \
  --checkpoint $G2_CKPT \
  --route-file $ROUTE \
  --output-json /root/autodl-tmp/carla-thesis/runs/eval_branch_b_g2_clamp_only/eval_results.json \
  --episodes 10 \
  --seed-start 1000 \
  --episode-length 7500 \
  --disable-dual-stream \
  --enable-guardrail-clamp > /root/autodl-tmp/carla-thesis/runs/eval_branch_b_g2_clamp_only/eval.log 2>&1
echo "=== Finished Branch B Clamp-Only on G2 ==="

# 4. Joint Branch A+B (Branch A-v2 Checkpoint + Dual-Stream + Clamp)
echo "=== Starting Joint Branch A+B ==="
mkdir -p /root/autodl-tmp/carla-thesis/runs/eval_branch_ab_joint
$PY -u /root/autodl-tmp/carla-thesis/a0_modern/evaluate_a0_modern.py \
  --project-root $PROJECT_ROOT \
  --town Town07 \
  --checkpoint $A_CKPT \
  --route-file $ROUTE \
  --output-json /root/autodl-tmp/carla-thesis/runs/eval_branch_ab_joint/eval_results.json \
  --episodes 10 \
  --seed-start 1000 \
  --episode-length 7500 \
  --enable-dual-stream \
  --arbitration-gain 1.5 \
  --max-arbitration-alpha 0.8 \
  --enable-guardrail-clamp > /root/autodl-tmp/carla-thesis/runs/eval_branch_ab_joint/eval.log 2>&1
echo "=== Finished Joint Branch A+B ==="
