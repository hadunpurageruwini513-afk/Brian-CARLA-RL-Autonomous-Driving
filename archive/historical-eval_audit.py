#!/usr/bin/env python3
import json
import os
import sys


ROOT = sys.argv[1]
for directory, _, files in os.walk(ROOT):
    for filename in sorted(files):
        if not filename.endswith(".json"):
            continue
        path = os.path.join(directory, filename)
        try:
            with open(path, "r") as handle:
                data = json.load(handle)
        except Exception:
            continue
        summary = data.get("summary", {})
        episodes = data.get("episodes", [])
        row = {
            "name": os.path.relpath(path, ROOT),
            "checkpoint_timestep": data.get("checkpoint_timestep"),
            "checkpoint_episode": data.get("checkpoint_episode"),
            "action": data.get("actor_action"),
            "n": summary.get("episodes", len(episodes)),
            "successes": summary.get("successes"),
            "mean_waypoint": (
                round(sum(float(e.get("distance_covered_source_metric", 0)) for e in episodes) / len(episodes), 2)
                if episodes else None
            ),
            "max_waypoint": summary.get("max_waypoint_index"),
            "reasons": [e.get("termination_reason") for e in episodes],
        }
        print(json.dumps(row, sort_keys=True))
