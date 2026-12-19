#!/usr/bin/env bash
set -Eeuo pipefail

REPRO=/root/autodl-tmp/carla-repro
CARLA_DIR="$REPRO/software/CARLA_0.9.8"
RUN_USER=carla098runner
RUN_HOME="$REPRO/runtime/carla-home"
RUN_DIR="$REPRO/runs/runtime"
PYTHON="$REPRO/envs/carla098-py37/bin/python"
EGG="$REPRO/src/carla-0.9.8-source/PythonAPI/carla/dist/carla-0.9.8-py3.7-linux-x86_64.egg"
PROBE="$REPRO/tools/runtime/probe_carla098.py"
SERVER_BIN="$CARLA_DIR/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping"

mkdir -p "$RUN_DIR" "$RUN_HOME/.runtime" "$CARLA_DIR/CarlaUE4/Saved"

if pgrep -f "^${SERVER_BIN} " >/dev/null; then
    echo "CARLA_ALREADY_RUNNING"
    PYTHONPATH="$EGG" "$PYTHON" "$PROBE"
    exit 0
fi

if ! id "$RUN_USER" >/dev/null 2>&1; then
    echo "Missing required non-root account: $RUN_USER" >&2
    exit 2
fi

timestamp=$(date +%Y%m%d-%H%M%S)
log="$RUN_DIR/carla-server-$timestamp.log"
wrapper_pid_file="$RUN_DIR/carla-wrapper.pid"
server_pid_file="$RUN_DIR/carla-server.pid"

chown -R "$RUN_USER:$RUN_USER" "$RUN_HOME" "$CARLA_DIR/CarlaUE4/Saved"
touch "$log"
chown "$RUN_USER:$RUN_USER" "$log"

nohup runuser -u "$RUN_USER" -- env \
    HOME="$RUN_HOME" \
    XDG_RUNTIME_DIR="$RUN_HOME/.runtime" \
    SDL_VIDEODRIVER=offscreen \
    SDL_HINT_CUDA_DEVICE=0 \
    "$CARLA_DIR/CarlaUE4.sh" \
    -RenderOffScreen \
    -nosound \
    -quality-level=Low \
    -carla-port=2000 \
    >>"$log" 2>&1 &

wrapper_pid=$!
printf '%s\n' "$wrapper_pid" >"$wrapper_pid_file"
printf '%s\n' "$log" >"$RUN_DIR/current-server-log.path"

for attempt in $(seq 1 60); do
    if ! kill -0 "$wrapper_pid" 2>/dev/null; then
        echo "CARLA_EXITED_BEFORE_RPC_READY attempt=$attempt" >&2
        tail -n 80 "$log" >&2
        exit 3
    fi
    if PYTHONPATH="$EGG" "$PYTHON" "$PROBE" --timeout 2 \
        >"$RUN_DIR/last-rpc-probe.json" 2>"$RUN_DIR/last-rpc-probe.err"; then
        server_pid=$(pgrep -f "^${SERVER_BIN} " | head -n 1)
        printf '%s\n' "$server_pid" >"$server_pid_file"
        echo "CARLA_RPC_READY wrapper_pid=$wrapper_pid server_pid=$server_pid log=$log"
        cat "$RUN_DIR/last-rpc-probe.json"
        exit 0
    fi
    sleep 2
done

echo "CARLA_RPC_START_TIMEOUT log=$log" >&2
tail -n 80 "$log" >&2
exit 4
