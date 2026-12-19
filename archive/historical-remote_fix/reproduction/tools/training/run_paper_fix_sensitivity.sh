#!/usr/bin/env bash
set -Eeuo pipefail
REPRO=/root/autodl-tmp/carla-repro
WT="$REPRO/worktrees/paper-protocol-fix-v1"
PY="$REPRO/envs/carla098-py37/bin/python"
EGG="$REPRO/src/carla-0.9.8-source/PythonAPI/carla/dist/carla-0.9.8-py3.7-linux-x86_64.egg"
DRIVER="$WT/reproduction/tools/training/paper_protocol_driver.py"
ROUTES="$WT/reproduction/routes/route-cycles.json"
ROOT="$REPRO/runs/paper-protocol-fix-v1/ppo/sensitivity-100k-v1"
LOG_ROOT="$ROOT/controller-logs"
FORMAL_VAE="$REPRO/runs/paper-protocol/vae/formal-seed0-50ep-v2/author-compatible/var_encoder_model.pth"
MODEL="$WT/autoencoder/model/var_encoder_model.pth"
TARGET=100000
mkdir -p "$ROOT" "$LOG_ROOT"
exec > >(tee -a "$LOG_ROOT/controller.log") 2>&1
echo "CONTROLLER_START $(date -Is)"
test -z "$(pgrep -f '[p]aper_protocol_driver.py' || true)"
git -C "$WT" merge-base --is-ancestor 74ecdaeaee44498467336cded4d8851933ef92f5 HEAD
git -C "$WT" diff --quiet HEAD -- simulation/environment.py reproduction/tools/training/paper_protocol_driver.py
test "$(readlink -f "$MODEL")" = "$FORMAL_VAE"
test "$(sha256sum "$FORMAL_VAE" | awk '{print $1}')" = e4235d63abad34730babb69e5393f916ae6b7ab69c720279b98179b563ed3525
ensure_carla() {
  if ! PYTHONPATH="$EGG" "$PY" "$REPRO/tools/runtime/probe_carla098.py" --timeout 10; then
    bash "$REPRO/tools/runtime/start_carla098.sh"
    PYTHONPATH="$EGG" "$PY" "$REPRO/tools/runtime/probe_carla098.py" --timeout 10
  fi
}
checkpoint_timestep() {
  "$PY" -c "import torch; print(int(torch.load('$1',map_location='cpu')['timestep']))"
}
run_variant() {
  local name="$1" progress="$2" checkpoint="$3"
  local out="$ROOT/$name" log="$LOG_ROOT/$name.log" resume_args=()
  echo "VARIANT_CHECK name=$name progress=$progress checkpoint=$checkpoint time=$(date -Is)"
  if [ -f "$out/latest.pt" ]; then
    local saved_timestep
    saved_timestep="$(checkpoint_timestep "$out/latest.pt")"
    if [ "$saved_timestep" -ge "$TARGET" ]; then
      echo "VARIANT_ALREADY_COMPLETE name=$name timestep=$saved_timestep"
      return
    fi
    resume_args=(--resume "$out/latest.pt")
    echo "VARIANT_RESUME name=$name timestep=$saved_timestep"
  elif [ -e "$out" ]; then
    echo "VARIANT_BLOCKED_PARTIAL_WITHOUT_CHECKPOINT name=$name out=$out" >&2
    return 2
  fi
  ensure_carla
  test -z "$(pgrep -f '[p]aper_protocol_driver.py' || true)"
  echo "VARIANT_START name=$name time=$(date -Is)"
  env PYTHONUNBUFFERED=1 PYTHONPATH="$WT:$WT/autoencoder:$EGG" "$PY" "$DRIVER" \
    --project-root "$WT" \
    --town Town07 \
    --output-dir "$out" \
    --route-file "$ROUTES" \
    --total-timesteps "$TARGET" \
    --episode-length 200000 \
    --episodes-per-update 10 \
    "${resume_args[@]}" \
    --seed 0 \
    --action-std-initial 0.2 \
    --action-std-after-switch 0.1 \
    --action-std-switch-timestep 1000000 \
    --route-laps 3 \
    --progress-reward-scale "$progress" \
    --checkpoint-frequency "$checkpoint" \
    --terminal-penalty 10 \
    --max-simulation-seconds 900 >"$log" 2>&1
  grep -q 'PAPER_PROTOCOL_TRAINING_TARGET_REACHED' "$log"
  test -f "$out/latest.pt"
  local final_timestep
  final_timestep="$(checkpoint_timestep "$out/latest.pt")"
  test "$final_timestep" -ge "$TARGET"
  echo "VARIANT_COMPLETE name=$name timestep=$final_timestep time=$(date -Is)"
  tail -n 20 "$log"
  ensure_carla
}
run_variant A-statefix-progress0-ckpt100-seed0-v1 0 100
run_variant B-statefix-progress1-ckpt100-seed0-v1 1 100
run_variant C-statefix-progress10-ckpt100-seed0-v1 10 100
run_variant D-statefix-progress10-ckpt20-seed0-v1 10 20
"$PY" "$WT/reproduction/tools/training/summarize_paper_fix_sensitivity.py" --root "$ROOT" --old-waypoint-limit 51
echo "CONTROLLER_COMPLETE $(date -Is)"
