#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/autodl-tmp/carla-thesis
PROJECT=$ROOT/worktrees/a0_modern_ppo_manual_curriculum_20261008_v1
PY=$ROOT/envs/py310-torch251-cu124/bin/python
OUT=$ROOT/runs/ppo_manual_straight_curve_full_seed0_smoke_v1

if [[ "${1:-}" == worker ]]; then
  set +e
  cd "$PROJECT"
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 "$PY" -u "$PROJECT/train_ppo_curve_straight.py" \
    --project-root "$PROJECT" --town Town07 --output-dir "$OUT" \
    --route-file "$PROJECT/reproduction/routes/route-cycles.json" \
    --curriculum-plan "$PROJECT/reproduction/curve_straight_curriculum_v1.json" \
    --stage-control-file "$OUT/stage-control.txt" \
    --total-timesteps 1000 --seed 0 --episode-length 200000 \
    --episodes-per-update 10 --action-std-initial 0.2 \
    --action-std-after-switch 0.1 --action-std-switch-timestep 1000000 \
    --route-laps 3 --progress-reward-scale 5.0 \
    --checkpoint-frequency 100 --terminal-penalty 10.0 \
    --max-simulation-seconds 900.0 --route-start-replay-frequency 0 \
    >"$OUT/train.log" 2>&1
  code=$?
  printf '%s\n' "$code" >"$OUT/exit-code.txt"
  exit "$code"
fi

test ! -e "$OUT"
if pgrep -af 'train_ppo_curve_straight.py|train_a0_modern.py|evaluate_a0_modern.py|record_.*demo' | grep -v 'pgrep -af'; then
  echo 'BUSY: another CARLA training, evaluation, or recording job exists'
  exit 3
fi
mkdir -p "$OUT"
cp /tmp/town07_manual_stage_initial_20261008.txt "$OUT/stage-control.txt"
screen -dmS town07-ppo-manual-smoke-20261008 bash /tmp/run_town07_manual_curriculum_smoke_20261008.sh worker
echo "SMOKE_STARTED output=$OUT"
