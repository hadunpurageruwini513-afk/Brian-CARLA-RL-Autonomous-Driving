#!/bin/bash
set -e
screen -S carla0916-display -X quit 2>/dev/null || true
sleep 1
screen -dmS carla0916-display bash -lc 'cd /root/autodl-tmp/carla-thesis/software/CARLA_0.9.16 && exec runuser -u carla -- env DISPLAY=:99 HOME=/root/autodl-tmp/carla-thesis/runtime/carla-home XDG_RUNTIME_DIR=/root/autodl-tmp/carla-thesis/runtime/carla-home/.runtime OMP_PROC_BIND=FALSE OMP_NUM_THREADS=48 NVIDIA_DRIVER_CAPABILITIES=all NVIDIA_VISIBLE_DEVICES=all VK_ICD_FILENAMES=/root/autodl-tmp/carla-thesis/runtime/nvidia_icd.json LD_LIBRARY_PATH=/root/autodl-tmp/carla-thesis/runtime/NVIDIA-Linux-x86_64-580.76.05 ./CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping CarlaUE4 -prefernvidia -RenderOffScreen -nosound -quality-level=Low -carla-port=2000 -log -stdout -FullStdOutLogOutput >/root/autodl-tmp/carla-thesis/logs/carla-vulkan-retry-20261005/server-xvfb.log 2>&1'
echo 'CARLA process launched, waiting for port 2000...'
for i in {1..35}; do
  if python3 -c 'import socket; s = socket.socket(); s.connect(("127.0.0.1", 2000)); s.close()' 2>/dev/null; then
    echo 'CARLA_PORT_2000_READY'
    exit 0
  fi
  sleep 1
done
echo 'Timeout waiting for CARLA port 2000'
exit 1
