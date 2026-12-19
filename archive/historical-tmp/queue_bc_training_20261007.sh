#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/autodl-tmp/carla-thesis
PROJECT=$ROOT/a0_modern
DATA=$ROOT/runs/behavior_expert_100d_20261007_v5
OUT=$ROOT/runs/behavior_expert_bc100d_20261007_v5
LOG=$ROOT/logs/behavior-expert-bc100d-20261007-v5.log
STATUS=$ROOT/logs/behavior-expert-bc100d-20261007-v5.status
PY=$ROOT/envs/py310-torch251-cu124/bin/python

if [[ "${1:-}" == worker ]]; then
  for i in $(seq 1 720); do
    if [[ -f "$DATA/exit-code.txt" ]]; then
      break
    fi
    if ! pgrep -f '^/root/autodl-tmp/carla-thesis/envs/py310-torch251-cu124/bin/python -u /root/autodl-tmp/carla-thesis/a0_modern/collect_carla_behavior_expert.py' >/dev/null; then
      echo 'COLLECTION_PROCESS_EXITED_WITHOUT_STATUS' >"$STATUS"
      exit 4
    fi
    sleep 30
  done
  if [[ ! -f "$DATA/exit-code.txt" ]]; then
    echo 'COLLECTION_WAIT_TIMEOUT' >"$STATUS"
    exit 4
  fi
  if [[ "$(cat "$DATA/exit-code.txt")" != 0 ]]; then
    echo 'COLLECTION_FAILED_NO_BC_TRAINING' >"$STATUS"
    exit 4
  fi
  grep -q 'EXPERT_COLLECTION_COMPLETE episodes=18' "$DATA/collect.log" || {
    echo 'COLLECTION_COMPLETION_MARKER_MISSING' >"$STATUS"
    exit 4
  }
  test ! -e "$OUT"
  test ! -e "$LOG"
  echo 'BC_TRAINING_STARTED' >"$STATUS"
  set +e
  PYTHONDONTWRITEBYTECODE=1 "$PY" -u "$PROJECT/train_carla_expert_bc.py" \
    --project-root "$PROJECT" --data-dir "$DATA" --output-dir "$OUT" \
    --seed 0 --epochs 50 --batch-size 512 --lr 1e-4 --patience 10 \
    >"$LOG" 2>&1
  code=$?
  printf '%s\n' "$code" >"$STATUS"
  if [[ -d "$OUT" ]]; then
    cp "$LOG" "$OUT/train.log"
    printf '%s\n' "$code" >"$OUT/exit-code.txt"
  fi
  exit "$code"
fi

test -f "$PROJECT/train_carla_expert_bc.py"
test -d "$DATA"
test ! -e "$OUT"
test ! -e "$LOG"
test ! -e "$STATUS"
screen -dmS town07-bc-after-expert-20261007-v5 bash /tmp/queue_bc_training_20261007.sh worker
echo "BC_QUEUED after=$DATA output=$OUT status=$STATUS"
