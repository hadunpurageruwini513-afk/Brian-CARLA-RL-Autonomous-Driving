#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/autodl-tmp/carla-thesis
LOG_DIR=$ROOT/logs/carla-resume-20261007
PY=$ROOT/envs/py310-torch251-cu124/bin/python
SERVER=$ROOT/software/CARLA_0.9.16/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping

if pgrep -af 'CarlaUE4-Linux-Shipping|train_a0_modern.py|evaluate_a0_modern.py|record_a0_modern_demo.py' | grep -v 'pgrep -af'; then
  echo 'BUSY: CARLA or workload already running'
  exit 3
fi
if "$PY" -c 'import socket; s=socket.socket(); s.settimeout(1); s.connect(("127.0.0.1",2000))' >/dev/null 2>&1; then
  echo 'BUSY: port 2000 already accepts connections'
  exit 3
fi
if screen -ls | grep -E 'carla0916-(xvfb|server)-resume-20261007' >/dev/null; then
  echo 'BUSY: target screen name already exists'
  exit 3
fi
test -x "$SERVER"
test -x "$PY"
mkdir -p "$LOG_DIR"
test ! -e "$LOG_DIR/server.log"
test ! -e "$LOG_DIR/xvfb.log"

screen -dmS carla0916-xvfb-resume-20261007 bash -lc "exec Xvfb :99 -screen 0 1024x768x24 -nolisten tcp -noreset >'$LOG_DIR/xvfb.log' 2>&1"
sleep 2
screen -dmS carla0916-server-resume-20261007 bash -lc "cd '$ROOT/software/CARLA_0.9.16' && exec runuser -u carla -- env DISPLAY=:99 HOME='$ROOT/runtime/carla-home' XDG_RUNTIME_DIR='$ROOT/runtime/carla-home/.runtime' VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json '$SERVER' CarlaUE4 -prefernvidia -RenderOffScreen -nosound -quality-level=Low -carla-port=2000 -log -stdout -FullStdOutLogOutput >'$LOG_DIR/server.log' 2>&1"

for i in $(seq 1 90); do
  if "$PY" -c 'import socket; s=socket.socket(); s.settimeout(1); s.connect(("127.0.0.1",2000))' >/dev/null 2>&1; then
    echo CARLA_PORT_READY
    pgrep -af 'CarlaUE4-Linux-Shipping|Xvfb' || true
    exit 0
  fi
  sleep 1
done
echo 'CARLA_START_TIMEOUT'
tail -30 "$LOG_DIR/server.log"
exit 1
