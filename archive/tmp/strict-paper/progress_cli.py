#!/usr/bin/env python3
import collections
import json
import os
import statistics

import torch


ROOT = os.path.dirname(os.path.abspath(__file__))
metrics_path = os.path.join(ROOT, "episode_metrics.json")
latest_path = os.path.join(ROOT, "latest.pt")
records = json.load(open(metrics_path)) if os.path.exists(metrics_path) else []

if records:
    last = records[-1]
    print(
        "progress episodes={} timestep={} last=start{} waypoint{} delta{} reward={:.2f} steps{} reason={}".format(
            len(records), last["timestep"], last["episode_start_waypoint_index"],
            last["current_waypoint_index"], last["delta_waypoint"],
            last["reward"], last["steps"], last["termination_reason"],
        )
    )
else:
    print("progress episodes=0 timestep=0")

for width in (10, 20, 50):
    window = records[-width:]
    if not window:
        continue
    deltas = [record["delta_waypoint"] for record in window]
    rewards = [record["reward"] for record in window]
    steps = [record["steps"] for record in window]
    reasons = collections.Counter(record["termination_reason"] for record in window)
    print(
        "last{} n={} starts={} delta_mean={:.2f} median={:.2f} max={} reward_mean={:.2f} steps_mean={:.1f} reasons={}".format(
            width, len(window), sorted(set(record["episode_start_waypoint_index"] for record in window)),
            statistics.mean(deltas), statistics.median(deltas), max(deltas),
            statistics.mean(rewards), statistics.mean(steps), dict(sorted(reasons.items())),
        )
    )

completions = [record for record in records if record["termination_reason"] == "route_complete"]
print("route_complete_count={} episodes={}".format(
    len(completions), [record["episode"] for record in completions[-10:]]
))

if os.path.exists(latest_path):
    checkpoint = torch.load(latest_path, map_location="cpu")
    print(
        "latest episode={} timestep={} update={} action_std={} buffer={} checkpoint_start={} checkpoint_frequency={}".format(
            checkpoint["episode"], checkpoint["timestep"], checkpoint["updates"],
            checkpoint["action_std"], checkpoint["buffer_sizes"],
            checkpoint["environment"]["checkpoint_waypoint_index"],
            checkpoint["environment"]["checkpoint_frequency"],
        )
    )
else:
    print("latest pending_until_first_10_episode_update")
