#!/usr/bin/env python3
import json
import math
import os
import statistics
import sys

import torch


ROOT = sys.argv[1]


def safe_load(path):
    try:
        return torch.load(path, map_location="cpu")
    except Exception:
        return None


def metric_summary(rows):
    start0 = [
        row
        for row in rows
        if int(row.get("episode_start_waypoint_index", -1)) == 0
    ]
    deltas = [float(row.get("distance_covered_source_metric", 0.0)) for row in start0]
    return {
        "new_episodes": len(rows),
        "start0_n": len(start0),
        "start0_mean": round(statistics.mean(deltas), 2) if deltas else None,
        "start0_median": round(statistics.median(deltas), 2) if deltas else None,
        "start0_max": round(max(deltas), 2) if deltas else None,
        "route_complete": sum(
            row.get("termination_reason") == "route_complete" for row in rows
        ),
        "start0_route_complete": sum(
            row.get("termination_reason") == "route_complete" for row in start0
        ),
        "last_start": (
            int(rows[-1].get("episode_start_waypoint_index", 0)) if rows else None
        ),
        "last_delta": (
            int(round(float(rows[-1].get("distance_covered_source_metric", 0))))
            if rows
            else None
        ),
    }


records = []
for directory, _, files in os.walk(ROOT):
    if "run_manifest.json" not in files:
        continue
    manifest_path = os.path.join(directory, "run_manifest.json")
    try:
        with open(manifest_path, "r") as handle:
            manifest = json.load(handle)
    except Exception:
        continue
    args = manifest.get("arguments", {})
    resume_path = args.get("resume")
    resume = safe_load(resume_path) if resume_path and os.path.exists(resume_path) else None
    base_episode = int(resume.get("episode", 0)) if resume else 0
    base_timestep = int(resume.get("timestep", 0)) if resume else 0
    latest_path = os.path.join(directory, "latest.pt")
    latest = safe_load(latest_path) if os.path.exists(latest_path) else None
    metrics_path = os.path.join(directory, "episode_metrics.json")
    rows = []
    if os.path.exists(metrics_path):
        try:
            with open(metrics_path, "r") as handle:
                all_rows = json.load(handle)
            rows = [
                row for row in all_rows if int(row.get("episode", 0)) > base_episode
            ]
        except Exception:
            pass
    summary = metric_summary(rows)
    optimizer = latest.get("optimizer_state_dict", {}) if latest else {}
    groups = optimizer.get("param_groups", [])
    record = {
        "name": os.path.basename(directory),
        "kind": os.path.relpath(directory, ROOT).split(os.sep)[0],
        "directory": directory,
        "base_episode": base_episode,
        "base_timestep": base_timestep,
        "end_episode": int(latest.get("episode", 0)) if latest else None,
        "end_timestep": int(latest.get("timestep", 0)) if latest else None,
        "end_update": int(latest.get("updates", 0)) if latest else None,
        "parent": resume_path,
        "initial_policy": args.get("initial_policy"),
        "lr": groups[0].get("lr") if groups else None,
        "action_std": latest.get("action_std") if latest else None,
        "replay": args.get("route_start_replay_frequency", 0),
        "checkpoint_frequency_arg": args.get("checkpoint_frequency"),
        "checkpoint_frequency_effective": (
            latest.get("environment", {}).get("checkpoint_frequency")
            if latest
            else None
        ),
        "checkpoint_waypoint": (
            latest.get("environment", {}).get("checkpoint_waypoint_index")
            if latest
            else None
        ),
        "progress": args.get("progress_reward_scale"),
        "terminal": args.get("terminal_penalty"),
        "lane": args.get("lane_deviation_penalty_scale", 0),
        "heading": args.get("heading_error_penalty_scale", 0),
        "speed_margin": args.get("speed_margin_penalty_scale", 0),
        "ppo_epochs": args.get("ppo_epochs", 7),
    }
    record.update(summary)
    records.append(record)

records.sort(key=lambda item: (item.get("end_timestep") or -1, item["name"]))
print("RUN_COUNT", len(records))
for record in records:
    if (record.get("end_timestep") or 0) < 1000000:
        continue
    compact = dict(record)
    compact["parent"] = (
        os.path.basename(os.path.dirname(record["parent"]))
        + "/"
        + os.path.basename(record["parent"])
        if record.get("parent")
        else None
    )
    compact.pop("directory", None)
    compact.pop("initial_policy", None)
    print(json.dumps(compact, sort_keys=True))
