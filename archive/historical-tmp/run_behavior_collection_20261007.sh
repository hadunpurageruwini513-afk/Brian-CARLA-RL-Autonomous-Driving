#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/autodl-tmp/carla-thesis
PROJECT=$ROOT/a0_modern
OUT=$ROOT/runs/behavior_expert_100d_20261007_v5
PY=$ROOT/envs/py310-torch251-cu124/bin/python
COLLECTOR=$PROJECT/collect_carla_behavior_expert.py
ROUTE=$PROJECT/reproduction/routes/route-cycles.json
API=$ROOT/software/CARLA_0.9.16/PythonAPI/carla

if [[ "${1:-}" == worker ]]; then
  set +e
  PYTHONDONTWRITEBYTECODE=1 "$PY" -u "$COLLECTOR" \
    --project-root "$PROJECT" --output-dir "$OUT" \
    --route-file "$ROUTE" --carla-pythonapi "$API" \
    --starts 0 200 400 600 800 1000 --repeats 3 \
    --max-steps 1500 --seed 2000 --behavior normal --speed-cap-ms 12 \
    >"$OUT/collect.log" 2>&1
  code=$?
  printf '%s\n' "$code" >"$OUT/exit-code.txt"
  exit "$code"
fi

test -f "$COLLECTOR"
test -f "$ROUTE"
test -d "$API/agents"
test ! -e "$OUT"
test "$(sha256sum "$ROUTE" | cut -d' ' -f1)" = '8bdb63fc818bf4ee96e77afbd4cf4bd7390c6571a275832cee717d06b9502a3f'
if pgrep -af 'train_a0_modern.py|evaluate_a0_modern.py|record_a0_modern_demo.py|collect_carla_behavior_expert.py' | grep -v 'pgrep -af'; then
  echo 'BUSY: another CARLA workload exists'
  exit 3
fi
"$PY" -c 'import socket; s=socket.socket(); s.settimeout(3); s.connect(("127.0.0.1",2000))'
mkdir -p "$OUT"
cp "$COLLECTOR" "$OUT/collector_source.py"
sha256sum "$COLLECTOR" "$ROUTE" "$PROJECT/autoencoder/model/var_encoder_model.pth" "$PROJECT/simulation/environment.py" >"$OUT/input-sha256.txt"
"$PY" -m pip show Shapely >"$OUT/shapely-package.txt"
screen -dmS town07-behavior-expert-20261007-v5 bash /tmp/run_behavior_collection_20261007.sh worker
echo "EXPERT_COLLECTION_STARTED output=$OUT"
