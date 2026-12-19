#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/autodl-tmp/carla-thesis
PROJECT=$ROOT/a0_modern
PY=$ROOT/envs/py310-torch251-cu124/bin/python
BC=$ROOT/runs/behavior_expert_bc100d_20261007_v5/bc_policy.pt
ROUTE=$PROJECT/reproduction/routes/route-cycles.json
OUT=$ROOT/runs/a_adaptive_kl_seed0_432747_v1

if [[ "${1:-}" == worker ]]; then
  set +e
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 "$PY" -u "$PROJECT/train_a0_modern.py" \
    --project-root "$PROJECT" --town Town07 --output-dir "$OUT" \
    --route-file "$ROUTE" --total-timesteps 432747 \
    --initial-policy "$OUT/bc_initial_policy.pt" \
    --expert-policy-path "$OUT/bc_reference_policy.pt" \
    --enable-adaptive-kl --beta-kl 0.5 --lambda-curv 2.0 \
    --seed 0 --episode-length 200000 --episodes-per-update 10 \
    --action-std-initial 0.2 --action-std-after-switch 0.1 \
    --action-std-switch-timestep 1000000 --route-laps 3 \
    --progress-reward-scale 5.0 --checkpoint-frequency 100 \
    --terminal-penalty 10.0 --max-simulation-seconds 900.0 \
    --route-start-replay-frequency 3 --initial-curriculum-waypoint 0 \
    >"$OUT/train.log" 2>&1
  code=$?
  printf '%s\n' "$code" >"$OUT/exit-code.txt"
  exit "$code"
fi

test -f "$BC"
test -f "$ROUTE"
test ! -e "$OUT"
test "$(sha256sum "$ROUTE" | cut -d' ' -f1)" = '8bdb63fc818bf4ee96e77afbd4cf4bd7390c6571a275832cee717d06b9502a3f'
test "$(cat "$ROOT/runs/behavior_expert_bc100d_20261007_v5/exit-code.txt")" = 0
if pgrep -af 'train_a0_modern.py|evaluate_a0_modern.py|record_a0_modern_demo.py|collect_carla_behavior_expert.py' | grep -v 'pgrep -af'; then
  echo 'BUSY: CARLA training/evaluation/collection already running'
  exit 3
fi
"$PY" -c 'import socket; s=socket.socket(); s.settimeout(3); s.connect(("127.0.0.1",2000))'
mkdir -p "$OUT"
cp "$BC" "$OUT/bc_initial_policy.pt"
cp "$BC" "$OUT/bc_reference_policy.pt"
sha256sum "$OUT/bc_initial_policy.pt" "$OUT/bc_reference_policy.pt" "$ROUTE" "$PROJECT/train_a0_modern.py" "$PROJECT/networks/on_policy/ppo/agent.py" "$PROJECT/simulation/environment.py" >"$OUT/input-sha256.txt"
screen -dmS town07-a-adaptive-kl-seed0-20261007 bash /tmp/run_a_adaptive_kl_20261007.sh worker
echo "A_STARTED output=$OUT budget=432747 episodes_per_update=10 expected_episodes_about_1000"
