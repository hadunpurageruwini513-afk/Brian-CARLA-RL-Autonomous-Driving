#!/usr/bin/env python3
"""Small strict-Python-3.7 CARLA 0.9.8 RPC health probe."""

import argparse
import json
import sys
import time

import carla


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--timeout", type=float, default=5.0)
    args = parser.parse_args()

    started = time.time()
    client = carla.Client(args.host, args.port)
    client.set_timeout(args.timeout)
    world = client.get_world()
    snapshot = world.get_snapshot()
    actors = world.get_actors()
    settings = world.get_settings()
    result = {
        "python": sys.version.split()[0],
        "client_version": client.get_client_version(),
        "server_version": client.get_server_version(),
        "map": world.get_map().name,
        "frame": int(snapshot.frame),
        "simulation_elapsed_seconds": float(snapshot.timestamp.elapsed_seconds),
        "synchronous_mode": bool(settings.synchronous_mode),
        "vehicles": len(actors.filter("vehicle.*")),
        "walkers": len(actors.filter("walker.pedestrian.*")),
        "rpc_wall_seconds": time.time() - started,
    }
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
