#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/autodl-tmp/carla-thesis
PROJECT=$ROOT/worktrees/a0_modern_ppo_curve_straight_20261008_v1
PY=$ROOT/envs/py310-torch251-cu124/bin/python
OUT=$ROOT/runs/ppo_curve_straight_seed0_432747_v1
ROUTE=$PROJECT/reproduction/routes/route-cycles.json
PLAN=$PROJECT/reproduction/curve_straight_curriculum_v1.json
FROZEN=$ROOT/runs/a0_modern_formal_seed0/latest.pt

if [[ "${1:-}" == worker ]]; then
  set +e
  cd "$PROJECT"
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 "$PY" -u "$PROJECT/train_ppo_curve_straight.py" \
    --project-root "$PROJECT" --town Town07 --output-dir "$OUT" \
    --route-file "$ROUTE" --curriculum-plan "$PLAN" \
    --total-timesteps 432747 --seed 0 --episode-length 200000 \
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
test -f "$FROZEN"
test "$(sha256sum "$FROZEN" | cut -d' ' -f1)" = 34ea4371cce81601618cf042ac08b1566874788de6d884569f107f0c7f952d4a
test "$(sha256sum "$ROUTE" | cut -d' ' -f1)" = 8bdb63fc818bf4ee96e77afbd4cf4bd7390c6571a275832cee717d06b9502a3f
test "$(cat "$ROOT/runs/ppo_curve_straight_seed0_smoke_20261008_v1/exit-code.txt")" = 0
if pgrep -af 'train_ppo_curve_straight.py|train_a0_modern.py|evaluate_a0_modern.py|record_.*demo' | grep -v 'pgrep -af'; then
  echo 'BUSY: another CARLA training, evaluation, or recording job exists'
  exit 3
fi
mkdir -p "$OUT"
sha256sum "$PROJECT/train_ppo_curve_straight.py" "$PROJECT/train_a0_modern.py" \
  "$PROJECT/simulation/environment.py" "$PROJECT/networks/on_policy/ppo/agent.py" \
  "$PROJECT/autoencoder/model/var_encoder_model.pth" "$PLAN" "$ROUTE" "$FROZEN" \
  >"$OUT/input-sha256.txt"
screen -dmS town07-ppo-curve-straight-20261008 bash /tmp/run_curve_straight_formal_20261008.sh worker
echo "TRAIN_STARTED output=$OUT target_steps=432747 curve_phase_steps=120000 updates_every=10_episodes"
