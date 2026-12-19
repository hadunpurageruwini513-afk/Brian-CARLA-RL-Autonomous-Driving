#!/usr/bin/env python3
"""Read-only checkpoint and CARLA actor inspection for YC11 diagnostics."""

import argparse
import collections
import hashlib
import json
import os
import sys

import torch


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_summary(value):
    tensors = 0
    nonfinite = []

    def visit(item, path):
        nonlocal tensors
        if torch.is_tensor(item):
            tensors += 1
            if not bool(torch.isfinite(item).all().item()):
                nonfinite.append(path)
        elif isinstance(item, dict):
            for key, child in item.items():
                visit(child, "{}.{}".format(path, key))
        elif isinstance(item, (list, tuple)):
            for index, child in enumerate(item):
                visit(child, "{}[{}]".format(path, index))

    visit(value, "root")
    return {"tensor_count": tensors, "nonfinite_paths": nonfinite}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()

    project_root = os.path.abspath(args.project_root)
    checkpoint_path = os.path.abspath(args.checkpoint)
    os.chdir(project_root)
    sys.path.insert(0, project_root)

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    buffer_sizes = {
        name: len(values) for name, values in checkpoint.get("buffer", {}).items()
    }
    checkpoint_result = {
        "path": checkpoint_path,
        "sha256": sha256(checkpoint_path),
        "format": checkpoint.get("format"),
        "timestep": checkpoint.get("timestep"),
        "episode": checkpoint.get("episode"),
        "updates": checkpoint.get("updates"),
        "action_std": checkpoint.get("action_std"),
        "buffer_sizes": buffer_sizes,
        "buffer_empty": not any(buffer_sizes.values()),
        "policy": tensor_summary(checkpoint.get("policy_state_dict", {})),
        "old_policy": tensor_summary(checkpoint.get("old_policy_state_dict", {})),
        "optimizer": tensor_summary(checkpoint.get("optimizer_state_dict", {})),
        "environment": checkpoint.get("environment"),
        "route_sha256": checkpoint.get("route_sha256"),
        "camera_preprocessing": checkpoint.get("camera_preprocessing"),
        "observation_semantics": checkpoint.get("observation_semantics"),
    }

    from simulation.connection import carla

    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(10.0)
    world = client.get_world()
    actor_records = []
    counts = collections.Counter()
    for actor in world.get_actors():
        type_id = str(actor.type_id)
        if type_id.startswith("vehicle."):
            category = "vehicle"
        elif type_id.startswith("sensor."):
            category = "sensor"
        elif type_id.startswith("walker."):
            category = "walker"
        elif type_id.startswith("controller."):
            category = "controller"
        else:
            continue
        counts[category] += 1
        actor_records.append({"id": int(actor.id), "type_id": type_id})

    settings = world.get_settings()
    result = {
        "checkpoint": checkpoint_result,
        "carla": {
            "map": world.get_map().name,
            "frame": int(world.get_snapshot().frame),
            "synchronous_mode": bool(settings.synchronous_mode),
            "actor_counts": dict(counts),
            "actors": actor_records,
        },
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
