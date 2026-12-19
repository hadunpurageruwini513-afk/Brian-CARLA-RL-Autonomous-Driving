#!/usr/bin/env bash
set -Eeuo pipefail

REPRO=/root/autodl-tmp/carla-repro
CARLA_DIR="$REPRO/software/CARLA_0.9.8"
RUN_DIR="$REPRO/runs/runtime"
SERVER_BIN="$CARLA_DIR/CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping"
SERVER_SCRIPT="$CARLA_DIR/CarlaUE4.sh"
RUNUSER_PREFIX="runuser -u carla098runner -- env HOME=$REPRO/runtime/carla-home"

mapfile -t server_pids < <(pgrep -f "^${SERVER_BIN} " || true)
mapfile -t script_pids < <(pgrep -f "^/bin/sh ${SERVER_SCRIPT} " || true)
mapfile -t runuser_pids < <(pgrep -f "^${RUNUSER_PREFIX} " || true)

if ((${#server_pids[@]} == 0 && ${#script_pids[@]} == 0 && ${#runuser_pids[@]} == 0)); then
    echo "CARLA_ALREADY_STOPPED"
    exit 0
fi

echo "CARLA_STOP_TARGETS server=${server_pids[*]:-none} script=${script_pids[*]:-none} runuser=${runuser_pids[*]:-none}"
if ((${#server_pids[@]})); then
    kill -TERM "${server_pids[@]}" 2>/dev/null || true
fi
if ((${#script_pids[@]})); then
    kill -TERM "${script_pids[@]}" 2>/dev/null || true
fi
if ((${#runuser_pids[@]})); then
    kill -TERM "${runuser_pids[@]}" 2>/dev/null || true
fi

for _ in $(seq 1 30); do
    if ! pgrep -f "^${SERVER_BIN} " >/dev/null && \
       ! pgrep -f "^/bin/sh ${SERVER_SCRIPT} " >/dev/null && \
       ! pgrep -f "^${RUNUSER_PREFIX} " >/dev/null; then
        break
    fi
    sleep 1
done

mapfile -t remaining_server < <(pgrep -f "^${SERVER_BIN} " || true)
mapfile -t remaining_script < <(pgrep -f "^/bin/sh ${SERVER_SCRIPT} " || true)
mapfile -t remaining_runuser < <(pgrep -f "^${RUNUSER_PREFIX} " || true)
if ((${#remaining_server[@]})); then
    kill -KILL "${remaining_server[@]}" 2>/dev/null || true
fi
if ((${#remaining_script[@]})); then
    kill -KILL "${remaining_script[@]}" 2>/dev/null || true
fi
if ((${#remaining_runuser[@]})); then
    kill -KILL "${remaining_runuser[@]}" 2>/dev/null || true
fi

sleep 2
if pgrep -f "^${SERVER_BIN} " >/dev/null || \
   pgrep -f "^/bin/sh ${SERVER_SCRIPT} " >/dev/null || \
   pgrep -f "^${RUNUSER_PREFIX} " >/dev/null; then
    echo "CARLA_ORPHAN_PROCESS_REMAINS" >&2
    pgrep -af "${CARLA_DIR}/CarlaUE4" >&2 || true
    exit 5
fi

mkdir -p "$RUN_DIR"
date -Is >"$RUN_DIR/last-clean-stop.txt"
echo "CARLA_STOPPED_NO_SERVER_SCRIPT_OR_RUNUSER_ORPHANS"
