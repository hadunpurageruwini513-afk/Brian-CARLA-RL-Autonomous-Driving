#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/autodl-tmp/carla-thesis
PROJECT=$ROOT/a0_modern
CK=$ROOT/runs/a0_modern_formal_seed0/latest.pt
ROUTE=$PROJECT/reproduction/routes/route-cycles.json
OUT=$ROOT/runs/interim_video_432747_20261007
PY=$ROOT/envs/py310-torch251-cu124/bin/python

if [[ "${1:-}" == worker ]]; then
  set +e
  PYTHONDONTWRITEBYTECODE=1 "$PY" -u "$PROJECT/record_a0_modern_demo.py" \
    --project-root "$PROJECT" --town Town07 --checkpoint "$CK" \
    --output-gif "$OUT/town07-start0-mean.gif" --output-json "$OUT/demo.json" \
    --track paper-protocol --route-file "$ROUTE" --route-laps 3 \
    --episode-length 7500 --seed 0 --action-std 0.2 \
    --width 480 --height 270 --sensor-tick 0.1 --max-frames 900 \
    >"$OUT/demo.log" 2>&1
  code=$?
  printf '%s\n' "$code" >"$OUT/exit-code.txt"
  exit "$code"
fi

test -f "$CK"
test -f "$ROUTE"
test ! -e "$OUT"
test "$(sha256sum "$CK" | cut -d' ' -f1)" = '34ea4371cce81601618cf042ac08b1566874788de6d884569f107f0c7f952d4a'
if pgrep -af 'train_a0_modern.py|evaluate_a0_modern.py|record_a0_modern_demo.py' | grep -v 'pgrep -af'; then
  echo 'BUSY: CARLA workload already running'
  exit 3
fi
"$PY" -c 'import socket; s=socket.socket(); s.settimeout(3); s.connect(("127.0.0.1",2000))'
mkdir -p "$OUT"
sha256sum "$CK" "$ROUTE" "$PROJECT/record_a0_modern_demo.py" "$PROJECT/simulation/environment.py" >"$OUT/input-sha256.txt"
screen -dmS town07-interim-video432747-20261007 bash /tmp/run_interim_video_20261007.sh worker
echo "VIDEO_STARTED output=$OUT"
