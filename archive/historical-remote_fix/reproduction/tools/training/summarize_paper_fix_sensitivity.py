#!/usr/bin/env python3
import argparse
import collections
import json
import os


def atomic_json_write(value, path):
    temporary = path + ".tmp"
    with open(temporary, "w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def summarize(path):
    metrics_path = os.path.join(path, "episode_metrics.json")
    manifest_path = os.path.join(path, "run_manifest.json")
    with open(metrics_path, "r") as handle:
        metrics = json.load(handle)
    with open(manifest_path, "r") as handle:
        manifest = json.load(handle)
    if not metrics:
        raise ValueError("empty metrics: {}".format(metrics_path))
    last = metrics[-1]
    last_ten = metrics[-10:]
    terminations = collections.Counter(
        record["termination_reason"] for record in metrics
    )
    return {
        "name": os.path.basename(path),
        "path": path,
        "revision": manifest["revision"],
        "arguments": manifest["arguments"],
        "episodes": len(metrics),
        "final_timestep": int(last["timestep"]),
        "max_waypoint_index": max(
            int(record["current_waypoint_index"]) for record in metrics
        ),
        "max_route_completion": max(
            float(record["route_completion"]) for record in metrics
        ),
        "mean_last_10_completion": sum(
            float(record["route_completion"]) for record in last_ten
        ) / len(last_ten),
        "mean_last_10_reward": sum(
            float(record["reward"]) for record in last_ten
        ) / len(last_ten),
        "route_successes": int(terminations.get("route_complete", 0)),
        "termination_counts": dict(terminations),
        "latest_checkpoint_exists": os.path.isfile(os.path.join(path, "latest.pt")),
    }


def rank_key(record):
    return (
        record["route_successes"],
        record["max_waypoint_index"],
        record["mean_last_10_completion"],
        record["mean_last_10_reward"],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--old-waypoint-limit", type=int, default=51)
    args = parser.parse_args()
    root = os.path.abspath(args.root)
    paths = sorted(
        entry.path
        for entry in os.scandir(root)
        if entry.is_dir() and os.path.isfile(os.path.join(entry.path, "episode_metrics.json"))
    )
    records = [summarize(path) for path in paths]
    if not records:
        raise RuntimeError("no completed sensitivity outputs found")
    ranking = sorted(records, key=rank_key, reverse=True)
    result = {
        "format": "paper-protocol-fix-sensitivity-summary-v1",
        "old_waypoint_limit": args.old_waypoint_limit,
        "old_limit_broken": ranking[0]["max_waypoint_index"] > args.old_waypoint_limit,
        "best_variant": ranking[0]["name"],
        "ranking": ranking,
    }
    output = os.path.join(root, "sensitivity-summary.json")
    atomic_json_write(result, output)
    print(json.dumps(result, indent=2, sort_keys=True))
    print("SENSITIVITY_SUMMARY_WRITTEN {}".format(output))


if __name__ == "__main__":
    main()
