#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/autodl-tmp/carla-thesis
PY=$ROOT/envs/py310-torch251-cu124/bin/python
SERVER=$ROOT/software/CARLA_0.9.16/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping
LOG_DIR=$ROOT/logs/carla-manual-balance-20261008

if pgrep -f '^/root/autodl-tmp/carla-thesis/envs/py310-torch251-cu124/bin/python.*(train|evaluate|collect)' >/dev/null; then
  echo 'BUSY: training/evaluation/collection is already running' >&2
  exit 3
fi
if pgrep -f '^[^ ]*Xvfb :99 ' >/dev/null || pgrep -f '^\./CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping ' >/dev/null; then
  echo 'BUSY: CARLA or Xvfb already running' >&2
  exit 3
fi
if "$PY" -c 'import socket; s=socket.socket(); s.settimeout(1); s.connect(("127.0.0.1",2000))' >/dev/null 2>&1; then
  echo 'BUSY: port 2000 already accepts connections' >&2
  exit 3
fi
test -x "$SERVER"
test -x "$PY"
test -f /etc/vulkan/icd.d/nvidia_icd.json
test ! -e "$LOG_DIR"
mkdir "$LOG_DIR"

screen -dmS carla-balance-xvfb-20261008 bash -lc "exec Xvfb :99 -screen 0 1024x768x24 -nolisten tcp -noreset >'$LOG_DIR/xvfb.log' 2>&1"
sleep 2
screen -dmS carla-balance-server-20261008 bash -lc "cd '$ROOT/software/CARLA_0.9.16' && exec runuser -u carla -- env DISPLAY=:99 HOME='$ROOT/runtime/carla-home' XDG_RUNTIME_DIR='$ROOT/runtime/carla-home/.runtime' VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json '$SERVER' CarlaUE4 -prefernvidia -RenderOffScreen -nosound -quality-level=Low -carla-port=2000 -log -stdout -FullStdOutLogOutput >'$LOG_DIR/server.log' 2>&1"

for i in $(seq 1 90); do
  if "$PY" -c 'import socket; s=socket.socket(); s.settimeout(1); s.connect(("127.0.0.1",2000))' >/dev/null 2>&1; then
    echo CARLA_PORT_READY
    pgrep -af 'CarlaUE4-Linux-Shipping|Xvfb' || true
    exit 0
  fi
  sleep 1
done

echo CARLA_START_TIMEOUT >&2
tail -30 "$LOG_DIR/server.log" >&2
exit 1
