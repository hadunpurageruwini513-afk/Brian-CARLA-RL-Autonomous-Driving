#!/usr/bin/env bash
set -euo pipefail

MODE=${1:?use smoke or formal}
ROOT=/root/autodl-tmp/carla-thesis
WT=$ROOT/worktrees/a0_modern_ppo_manual_balance_ep180_v1
PARENT=$ROOT/runs/ppo_manual_straight_curve_full_seed0_v1/best.pt
PY=$ROOT/envs/py310-torch251-cu124/bin/python

case "$MODE" in
  smoke)
    OUT=$ROOT/runs/ppo_manual_balance_ep180_smoke_v2
    LIMIT=100000
    ;;
  formal)
    OUT=$ROOT/runs/ppo_manual_balance_from_ep180_seed0_v1
    # A calibration pause, not an automatic curriculum-stage transition.
    LIMIT=200000
    ;;
  *)
    echo "Invalid mode: $MODE" >&2
    exit 2
    ;;
esac

test -f "$PARENT"
test -f "$OUT/stage-control.txt"
test -f "$WT/train_ppo_manual_balanced.py"
test -f "$WT/reproduction/manual_balance_from_ep180_v1.json"
test ! -e "$OUT/exit-code.txt"

set +e
PYTHONDONTWRITEBYTECODE=1 "$PY" -u "$WT/train_ppo_manual_balanced.py" \
  --project-root "$WT" \
  --town Town07 \
  --output-dir "$OUT" \
  --route-file "$WT/reproduction/routes/route-cycles.json" \
  --curriculum-plan "$WT/reproduction/manual_balance_from_ep180_v1.json" \
  --stage-control-file "$OUT/stage-control.txt" \
  --fork-from "$PARENT" \
  --total-timesteps "$LIMIT" \
  --seed 0 \
  --episode-length 200000 \
  --episodes-per-update 10 \
  --action-std-initial 0.2 \
  --action-std-after-switch 0.2 \
  --action-std-switch-timestep 2200001 \
  --route-laps 3 \
  --progress-reward-scale 5.0 \
  --checkpoint-frequency 100 \
  --terminal-penalty 10.0 \
  --max-simulation-seconds 900.0 \
  --route-start-replay-frequency 0 \
  >"$OUT/train.log" 2>&1
RC=$?
printf '%s\n' "$RC" >"$OUT/exit-code.txt"
exit "$RC"
