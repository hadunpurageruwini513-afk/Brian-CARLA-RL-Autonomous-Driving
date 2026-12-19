#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/autodl-tmp/carla-thesis
G2=$ROOT/runs/g2_bc_to_ppo_seed0_432747_v1
STATUS=$ROOT/logs/queue-a-after-g2-20261007.status

if [[ "${1:-}" == worker ]]; then
  for i in $(seq 1 2880); do
    if [[ -f "$G2/exit-code.txt" ]]; then
      break
    fi
    if ! pgrep -f '^/root/autodl-tmp/carla-thesis/envs/py310-torch251-cu124/bin/python -u /root/autodl-tmp/carla-thesis/a0_modern/train_a0_modern.py' >/dev/null; then
      echo G2_PROCESS_EXITED_WITHOUT_STATUS >"$STATUS"
      exit 4
    fi
    sleep 30
  done
  if [[ ! -f "$G2/exit-code.txt" ]]; then
    echo G2_WAIT_TIMEOUT >"$STATUS"
    exit 4
  fi
  if [[ "$(cat "$G2/exit-code.txt")" != 0 ]] || \
     ! grep -q 'PAPER_PROTOCOL_TRAINING_TARGET_REACHED' "$G2/train.log"; then
    echo G2_FAILED_NO_A_TRAINING >"$STATUS"
    exit 4
  fi
  bash /tmp/run_a_adaptive_kl_20261007.sh >"$ROOT/logs/queue-a-after-g2-20261007.log" 2>&1
  echo A_LAUNCHED >"$STATUS"
  exit 0
fi

test -d "$G2"
test ! -e "$STATUS"
test -f /tmp/run_a_adaptive_kl_20261007.sh
screen -dmS town07-a-after-g2-20261007 bash /tmp/queue_a_after_g2_20261007.sh worker
echo "A_QUEUED after=$G2 status=$STATUS"
