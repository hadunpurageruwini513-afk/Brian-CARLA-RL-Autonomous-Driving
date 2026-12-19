#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/autodl-tmp/carla-thesis
PROJECT=$ROOT/a0_modern
CK=$ROOT/runs/a0_modern_formal_seed0/latest.pt
ROUTE=$PROJECT/reproduction/routes/route-cycles.json
OUT=$ROOT/runs/interim_eval_432747_20261007
PY=$ROOT/envs/py310-torch251-cu124/bin/python

if [[ "${1:-}" == worker ]]; then
  set +e
  PYTHONDONTWRITEBYTECODE=1 "$PY" -u "$PROJECT/evaluate_a0_modern.py" \
    --project-root "$PROJECT" --town Town07 --checkpoint "$CK" \
    --route-file "$ROUTE" --output-json "$OUT/eval_results.json" \
    --episodes 10 --seed-start 1000 --episode-length 7500 --route-laps 3 \
    >"$OUT/eval.log" 2>&1
  code=$?
  printf '%s\n' "$code" >"$OUT/exit-code.txt"
  exit "$code"
fi

test -f "$CK"
test -f "$ROUTE"
test -x "$PY"
test ! -e "$OUT"
test "$(sha256sum "$CK" | cut -d' ' -f1)" = '34ea4371cce81601618cf042ac08b1566874788de6d884569f107f0c7f952d4a'
test "$(sha256sum "$ROUTE" | cut -d' ' -f1)" = '8bdb63fc818bf4ee96e77afbd4cf4bd7390c6571a275832cee717d06b9502a3f'
if pgrep -af 'train_a0_modern.py|evaluate_a0_modern.py|record_a0_modern_demo.py' | grep -v 'pgrep -af'; then
  echo 'BUSY: training/evaluation/recording already running'
  exit 3
fi
"$PY" -c 'import socket; s=socket.socket(); s.settimeout(3); s.connect(("127.0.0.1",2000))'
mkdir -p "$OUT"
sha256sum "$CK" "$ROUTE" "$PROJECT/evaluate_a0_modern.py" "$PROJECT/simulation/environment.py" >"$OUT/input-sha256.txt"
screen -dmS town07-interim-eval432747-20261007 bash /tmp/run_interim_eval_20261007.sh worker
echo "EVAL_STARTED output=$OUT"
