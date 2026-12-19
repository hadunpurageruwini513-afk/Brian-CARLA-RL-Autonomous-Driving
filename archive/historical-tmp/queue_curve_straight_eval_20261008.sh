#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/autodl-tmp/carla-thesis
PROJECT=$ROOT/worktrees/a0_modern_ppo_curve_straight_20261008_v1
PY=$ROOT/envs/py310-torch251-cu124/bin/python
TRAIN=$ROOT/runs/ppo_curve_straight_seed0_432747_v1
OUT=$ROOT/runs/eval_ppo_curve_straight_seed0_432747_v1_latest
STATUS=$ROOT/logs/queue_curve_straight_eval_20261008.status
ROUTE=$PROJECT/reproduction/routes/route-cycles.json

if [[ "${1:-}" == worker ]]; then
  for i in $(seq 1 1440); do
    if [[ -f "$TRAIN/exit-code.txt" ]]; then
      break
    fi
    if ! pgrep -f '^/root/autodl-tmp/carla-thesis/envs/py310-torch251-cu124/bin/python -u /root/autodl-tmp/carla-thesis/worktrees/a0_modern_ppo_curve_straight_20261008_v1/train_ppo_curve_straight.py' >/dev/null; then
      echo TRAIN_PROCESS_EXITED_WITHOUT_STATUS >"$STATUS"
      exit 4
    fi
    sleep 30
  done
  if [[ ! -f "$TRAIN/exit-code.txt" ]]; then
    echo TRAIN_WAIT_TIMEOUT >"$STATUS"
    exit 4
  fi
  if [[ "$(cat "$TRAIN/exit-code.txt")" != 0 ]] || \
     ! grep -q 'PAPER_PROTOCOL_TRAINING_TARGET_REACHED' "$TRAIN/train.log" || \
     [[ ! -s "$TRAIN/latest.pt" ]]; then
    echo TRAIN_FAILED_NO_EVALUATION >"$STATUS"
    exit 4
  fi
  test ! -e "$OUT"
  mkdir -p "$OUT"
  sha256sum "$TRAIN/latest.pt" "$ROUTE" "$PROJECT/evaluate_a0_modern.py" >"$OUT/input-sha256.txt"
  echo EVALUATION_STARTED >"$STATUS"
  set +e
  cd "$PROJECT"
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 "$PY" -u "$PROJECT/evaluate_a0_modern.py" \
    --project-root "$PROJECT" --town Town07 --checkpoint "$TRAIN/latest.pt" \
    --route-file "$ROUTE" --output-json "$OUT/eval_results.json" \
    --episodes 10 --seed-start 1000 --episode-length 7500 --route-laps 3 \
    --disable-dual-stream --disable-guardrail-clamp \
    >"$OUT/eval.log" 2>&1
  code=$?
  printf '%s\n' "$code" >"$OUT/exit-code.txt"
  printf 'EVALUATION_EXIT_%s\n' "$code" >"$STATUS"
  exit "$code"
fi

test -d "$TRAIN"
test ! -e "$STATUS"
test ! -e "$OUT"
screen -dmS town07-ppo-curve-straight-eval-queue-20261008 bash /tmp/queue_curve_straight_eval_20261008.sh worker
echo "EVAL_QUEUED after=$TRAIN output=$OUT status=$STATUS"
