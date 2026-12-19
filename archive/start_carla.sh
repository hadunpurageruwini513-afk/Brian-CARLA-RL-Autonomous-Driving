#!/bin/bash
set -e
screen -S carla0916-display -X quit 2>/dev/null || true
screen -S carla0916-xvfb -X quit 2>/dev/null || true
sleep 1
screen -wipe 2>/dev/null || true
screen -dmS carla0916-xvfb Xvfb :99 -screen 0 1024x768x24 -nolisten tcp -noreset
sleep 1
screen -dmS carla0916-display bash -lc 'cd /root/autodl-tmp/carla-thesis/software/CARLA_0.9.16 && exec runuser -u carla -- env DISPLAY=:99 HOME=/root/autodl-tmp/carla-thesis/runtime/carla-home XDG_RUNTIME_DIR=/root/autodl-tmp/carla-thesis/runtime/carla-home/.runtime VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json ./CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping CarlaUE4 -prefernvidia -RenderOffScreen -nosound -quality-level=Low -carla-port=2000 -log -stdout -FullStdOutLogOutput >/root/autodl-tmp/carla-thesis/logs/carla-vulkan-retry-20261005/server-xvfb.log 2>&1'
echo "CARLA process launched, waiting for port 2000..."
for i in {1..40}; do
  if /root/autodl-tmp/carla-thesis/envs/py310-torch251-cu124/bin/python -c 'import socket; s = socket.socket(); s.connect(("127.0.0.1", 2000)); s.close()' 2>/dev/null; then
    echo "CARLA_PORT_2000_READY"
    exit 0
  fi
  sleep 1
done
echo "Timeout waiting for CARLA port 2000"
exit 1
