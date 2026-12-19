#!/usr/bin/env bash
set -Eeuo pipefail
REPRO=/root/autodl-tmp/carla-repro
WT="$REPRO/worktrees/paper-protocol-eval-v1"
PY="$REPRO/envs/carla098-py37/bin/python"
EGG="$REPRO/src/carla-0.9.8-source/PythonAPI/carla/dist/carla-0.9.8-py3.7-linux-x86_64.egg"
DRIVER="$WT/reproduction/tools/training/paper_protocol_driver.py"
EVALUATOR="$WT/reproduction/tools/evaluation/paper_fix_town07_eval.py"
SELECTOR="$WT/reproduction/tools/evaluation/select_town07_eval_candidate.py"
ROUTES="$WT/reproduction/routes/route-cycles.json"
SENS_ROOT="$REPRO/runs/paper-protocol-fix-v1/ppo/sensitivity-100k-v1"
ROOT="$REPRO/runs/paper-protocol-fix-v1/ppo/town07-until-eval-gate-v1"
LOG_ROOT="$ROOT/logs"
EVAL_ROOT="$ROOT/evaluations"
EXT_ROOT="$ROOT/extensions"
MODEL="$WT/autoencoder/model/var_encoder_model.pth"
FORMAL_VAE="$REPRO/runs/paper-protocol/vae/formal-seed0-50ep-v2/author-compatible/var_encoder_model.pth"
mkdir -p "$ROOT" "$LOG_ROOT" "$EVAL_ROOT" "$EXT_ROOT"
exec > >(tee -a "$LOG_ROOT/controller.log") 2>&1
echo "TOWN07_GATE_CONTROLLER_START $(date -Is)"
git -C "$WT" merge-base --is-ancestor b9db90300402c390236a723a83009711a8647059 HEAD
git -C "$WT" diff --quiet HEAD -- simulation/environment.py reproduction/tools/training/paper_protocol_driver.py reproduction/tools/evaluation/paper_fix_town07_eval.py
test "$(readlink -f "$MODEL")" = "$FORMAL_VAE"
test "$(sha256sum "$MODEL" | awk '{print $1}')" = e4235d63abad34730babb69e5393f916ae6b7ab69c720279b98179b563ed3525
while [ ! -f "$SENS_ROOT/sensitivity-summary.json" ]; do
  if ! pgrep -f '[r]un_paper_fix_sensitivity.sh' >/dev/null; then
    echo "SENSITIVITY_CONTROLLER_EXITED_WITHOUT_SUMMARY" >&2
    exit 2
  fi
  echo "WAITING_FOR_SENSITIVITY $(date -Is)"
  sleep 60
done
while pgrep -f '[p]aper_protocol_driver.py' >/dev/null; do sleep 5; done
ensure_carla() {
  if ! PYTHONPATH="$EGG" "$PY" "$REPRO/tools/runtime/probe_carla098.py" --timeout 10 >&2; then
    bash "$REPRO/tools/runtime/start_carla098.sh" >&2
    PYTHONPATH="$EGG" "$PY" "$REPRO/tools/runtime/probe_carla098.py" --timeout 10 >&2
  fi
}
evaluate_checkpoint() {
  local label="$1" checkpoint="$2" episodes="$3" scope="$4"
  local directory="$EVAL_ROOT/$scope" output="$directory/$label.json" log="$LOG_ROOT/eval-$scope-$label.log"
  mkdir -p "$directory"
  if [ -f "$output" ] && "$PY" -c "import json; x=json.load(open('$output')); assert len(x.get('episodes',[]))==$episodes and 'summary' in x"; then
    echo "EVALUATION_ALREADY_COMPLETE label=$label episodes=$episodes"
    return
  fi
  test ! -e "$output"
  test -z "$(pgrep -f '[p]aper_protocol_driver.py|[p]aper_fix_town07_eval.py' || true)"
  ensure_carla
  echo "EVALUATION_START label=$label episodes=$episodes checkpoint=$checkpoint time=$(date -Is)"
  env PYTHONUNBUFFERED=1 PYTHONPATH="$WT:$WT/autoencoder:$EGG" "$PY" "$EVALUATOR" \
    --project-root "$WT" \
    --checkpoint "$checkpoint" \
    --route-file "$ROUTES" \
    --output "$output" \
    --episodes "$episodes" \
    --episode-length 200000 \
    --max-simulation-seconds 900 \
    --seed 0 >"$log" 2>&1
  grep -q 'PAPER_TOWN07_EVALUATION_COMPLETE' "$log"
  "$PY" -c "import json; x=json.load(open('$output')); assert len(x['episodes'])==$episodes and 'summary' in x; print('EVALUATION_COMPLETE','$label',x['summary'])"
  ensure_carla
}
select_scope() {
  local scope="$1" output="$2"
  "$PY" "$SELECTOR" --root "$EVAL_ROOT/$scope" --output "$output" >"$LOG_ROOT/select-$scope.log"
}
checkpoint_value() {
  "$PY" -c "import json; print(json.load(open('$1'))['best']['checkpoint'])"
}
quick_passes() {
  "$PY" -c "import json,sys; s=json.load(open('$1'))['best']['summary']; sys.exit(0 if s['episodes']>=5 and s['successes']>=4 else 1)"
}
formal_passes() {
  "$PY" -c "import json,sys; s=json.load(open('$1'))['summary']; sys.exit(0 if s['episodes']==30 and s['successes']>=24 else 1)"
}
run_extension() {
  local source_checkpoint="$1" target="$2" label="$3"
  local out="$EXT_ROOT/$label" log="$LOG_ROOT/train-$label.log" resume="$source_checkpoint"
  if [ -f "$out/latest.pt" ]; then
    local saved
    saved="$($PY -c "import torch; print(int(torch.load('$out/latest.pt',map_location='cpu')['timestep']))")"
    if [ "$saved" -ge "$target" ]; then echo "EXTENSION_ALREADY_COMPLETE label=$label timestep=$saved" >&2; echo "$out/latest.pt"; return; fi
    resume="$out/latest.pt"
  elif [ -e "$out" ]; then
    echo "EXTENSION_PARTIAL_WITHOUT_CHECKPOINT label=$label" >&2
    return 2
  fi
  mapfile -t params < <("$PY" -c "import torch; a=torch.load('$resume',map_location='cpu')['arguments']; keys=('episode_length','episodes_per_update','seed','action_std_initial','action_std_after_switch','action_std_switch_timestep','route_laps','progress_reward_scale','checkpoint_frequency','terminal_penalty','max_simulation_seconds'); [print(a[k]) for k in keys]")
  test -z "$(pgrep -f '[p]aper_protocol_driver.py|[p]aper_fix_town07_eval.py' || true)"
  ensure_carla
  echo "EXTENSION_START label=$label target=$target source=$resume time=$(date -Is)" >&2
  env PYTHONUNBUFFERED=1 PYTHONPATH="$WT:$WT/autoencoder:$EGG" "$PY" "$DRIVER" \
    --project-root "$WT" \
    --town Town07 \
    --output-dir "$out" \
    --route-file "$ROUTES" \
    --total-timesteps "$target" \
    --episode-length "${params[0]}" \
    --episodes-per-update "${params[1]}" \
    --resume "$resume" \
    --seed "${params[2]}" \
    --action-std-initial "${params[3]}" \
    --action-std-after-switch "${params[4]}" \
    --action-std-switch-timestep "${params[5]}" \
    --route-laps "${params[6]}" \
    --progress-reward-scale "${params[7]}" \
    --checkpoint-frequency "${params[8]}" \
    --terminal-penalty "${params[9]}" \
    --max-simulation-seconds "${params[10]}" >"$log" 2>&1
  grep -q 'PAPER_PROTOCOL_TRAINING_TARGET_REACHED' "$log"
  test -f "$out/latest.pt"
  echo "EXTENSION_COMPLETE label=$label checkpoint=$out/latest.pt time=$(date -Is)" >&2
  echo "$out/latest.pt"
}
formal_evaluate_or_continue() {
  local stage="$1" selection="$2"
  if ! quick_passes "$selection"; then return 1; fi
  local checkpoint formal_output
  checkpoint="$(checkpoint_value "$selection")"
  formal_output="$EVAL_ROOT/formal-$stage-30ep.json"
  evaluate_checkpoint "formal-$stage-30ep" "$checkpoint" 30 "formal-$stage"
  cp "$EVAL_ROOT/formal-$stage/formal-$stage-30ep.json" "$formal_output"
  if formal_passes "$formal_output"; then
    printf 'TOWN07_EVAL_GATE_PASSED stage=%s checkpoint=%s evaluation=%s time=%s\n' "$stage" "$checkpoint" "$formal_output" "$(date -Is)" | tee "$ROOT/TOWN07_EVAL_GATE_PASSED"
    return 0
  fi
  return 1
}
echo "CANDIDATE_EVALUATIONS_START $(date -Is)"
for directory in "$SENS_ROOT"/[ABCD]-*; do
  [ -f "$directory/best.pt" ] || continue
  label="$(basename "$directory")-best-3ep"
  evaluate_checkpoint "$label" "$directory/best.pt" 3 candidates
done
CANDIDATE_SELECTION="$ROOT/candidate-evaluation-selection.json"
select_scope candidates "$CANDIDATE_SELECTION"
SOURCE="$(checkpoint_value "$CANDIDATE_SELECTION")"
echo "CANDIDATE_SELECTED checkpoint=$SOURCE"
for target in 300000 700000 2000000; do
  stage="${target}steps"
  latest="$(run_extension "$SOURCE" "$target" "$stage")"
  scope="quick-$stage"
  evaluate_checkpoint "$stage-latest-5ep" "$latest" 5 "$scope"
  best_path="$EXT_ROOT/$stage/best.pt"
  if [ -f "$best_path" ]; then evaluate_checkpoint "$stage-best-5ep" "$best_path" 5 "$scope"; fi
  STAGE_SELECTION="$ROOT/$stage-evaluation-selection.json"
  select_scope "$scope" "$STAGE_SELECTION"
  if formal_evaluate_or_continue "$stage" "$STAGE_SELECTION"; then exit 0; fi
  SOURCE="$latest"
done
printf 'TOWN07_EVAL_GATE_NOT_REACHED time=%s\n' "$(date -Is)" | tee "$ROOT/TOWN07_EVAL_GATE_NOT_REACHED"
exit 3
