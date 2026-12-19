#!/usr/bin/env python3
import collections
import json
import os
import statistics
import sys

import torch


ROOT = sys.argv[1]
START_INDEX = int(sys.argv[2]) if len(sys.argv) > 2 else 1
END_INDEX = int(sys.argv[3]) if len(sys.argv) > 3 else 10 ** 9


def load_checkpoint(path):
    if not path or not os.path.exists(path):
        return None
    try:
        return torch.load(path, map_location="cpu")
    except Exception:
        return None


def mean(values):
    return round(statistics.mean(values), 2) if values else None


def median(values):
    return round(statistics.median(values), 2) if values else None


def metric_summary(rows):
    start0 = [r for r in rows if int(r.get("episode_start_waypoint_index", -1)) == 0]
    ordinary = [r for r in rows if int(r.get("episode_start_waypoint_index", -1)) != 0]
    def values(group):
        return [float(r.get("distance_covered_source_metric", 0.0)) for r in group]
    sv = values(start0)
    ov = values(ordinary)
    return {
        "new_eps": len(rows),
        "start0_n": len(start0),
        "start0_mean": mean(sv),
        "start0_median": median(sv),
        "start0_max": round(max(sv), 2) if sv else None,
        "ordinary_n": len(ordinary),
        "ordinary_mean": mean(ov),
        "ordinary_median": median(ov),
        "ordinary_max": round(max(ov), 2) if ov else None,
        "route_complete": sum(r.get("termination_reason") == "route_complete" for r in rows),
        "start0_complete": sum(r.get("termination_reason") == "route_complete" for r in start0),
        "reasons": dict(collections.Counter(r.get("termination_reason") for r in rows)),
    }


def get_lr(checkpoint):
    if not checkpoint:
        return None
    groups = checkpoint.get("optimizer_state_dict", {}).get("param_groups", [])
    return groups[0].get("lr") if groups else None


def compact_parent(path):
    if not path:
        return None
    parent = os.path.basename(os.path.dirname(path))
    return parent + "/" + os.path.basename(path)


records = []
for directory, _, files in os.walk(ROOT):
    if "run_manifest.json" not in files:
        continue
    manifest_path = os.path.join(directory, "run_manifest.json")
    with open(manifest_path, "r") as handle:
        manifest = json.load(handle)
    args = manifest.get("arguments", {})
    resume_path = args.get("resume")
    initial_policy = args.get("initial_policy")
    source = load_checkpoint(resume_path)
    base_episode = int(source.get("episode", 0)) if source else 0
    base_timestep = int(source.get("timestep", 0)) if source else 0
    latest_path = os.path.join(directory, "latest.pt")
    latest = load_checkpoint(latest_path)
    metrics_path = os.path.join(directory, "episode_metrics.json")
    rows = []
    if os.path.exists(metrics_path):
        try:
            with open(metrics_path, "r") as handle:
                all_rows = json.load(handle)
            rows = [r for r in all_rows if int(r.get("episode", 0)) > base_episode]
        except Exception:
            pass
    effective_args = dict(args)
    if latest and latest.get("arguments"):
        effective_args.update(latest["arguments"])
    env = latest.get("environment", {}) if latest else {}
    mode = "resume" if resume_path else ("initial_policy" if initial_policy else "scratch")
    stat = os.stat(manifest_path)
    record = {
        "time": int(stat.st_mtime),
        "name": os.path.basename(directory),
        "section": os.path.relpath(directory, ROOT).split(os.sep)[0],
        "mode": mode,
        "parent": compact_parent(resume_path or initial_policy),
        "base_ep": base_episode,
        "base_ts": base_timestep,
        "end_ep": int(latest.get("episode", 0)) if latest else None,
        "end_ts": int(latest.get("timestep", 0)) if latest else None,
        "updates": int(latest.get("updates", 0)) if latest else None,
        "target_ts": args.get("total_timesteps"),
        "lr": get_lr(latest),
        "a0": effective_args.get("action_std_initial"),
        "a1": effective_args.get("action_std_after_switch"),
        "aswitch": effective_args.get("action_std_switch_timestep"),
        "acurrent": latest.get("action_std") if latest else None,
        "replay": effective_args.get("route_start_replay_frequency", 0),
        "curr_arg": effective_args.get("checkpoint_frequency"),
        "curr_eff": env.get("checkpoint_frequency"),
        "frontier": env.get("checkpoint_waypoint_index"),
        "progress": effective_args.get("progress_reward_scale", 0.0),
        "terminal": effective_args.get("terminal_penalty"),
        "lane": effective_args.get("lane_deviation_penalty_scale", 0.0),
        "heading": effective_args.get("heading_error_penalty_scale", 0.0),
        "speed": effective_args.get("speed_margin_penalty_scale", 0.0),
        "epochs": effective_args.get("ppo_epochs", 7),
        "ep_len": effective_args.get("episode_length"),
        "ep_update": effective_args.get("episodes_per_update"),
        "route_laps": effective_args.get("route_laps"),
        "seed": effective_args.get("seed"),
        "format": manifest.get("format"),
        "obs": manifest.get("observation_semantics"),
        "camera": manifest.get("camera_preprocessing"),
        "temporal": manifest.get("temporal_semantics"),
        "revision": manifest.get("revision"),
        "route_sha": manifest.get("route_sha256"),
        "checkpoint_format": latest.get("format") if latest else None,
    }
    record.update(metric_summary(rows))
    records.append(record)

records.sort(key=lambda x: (x["time"], x["name"]))
for index, record in enumerate(records, 1):
    record["index"] = index
    if START_INDEX <= index <= END_INDEX:
        print(json.dumps(record, sort_keys=True))
