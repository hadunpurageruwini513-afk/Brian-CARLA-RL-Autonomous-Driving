import argparse
import json
import os

import torch


PAPER_ARGUMENTS = {
    "action_std_after_switch": 0.1,
    "action_std_initial": 0.2,
    "action_std_switch_timestep": 1000000,
    "checkpoint_frequency": 100,
    "episode_length": 7500,
    "episodes_per_update": 10,
    "ppo_epochs": 7,
    "progress_reward_scale": 0.0,
    "route_start_replay_frequency": 0,
    "seed": 0,
    "terminal_penalty": 10.0,
    "town": "Town07",
}


def load_json(path):
    try:
        with open(path) as handle:
            return json.load(handle)
    except Exception:
        return None


def checkpoint_summary(run_dir):
    candidates = [
        os.path.join(run_dir, "latest.pt"),
        os.path.join(run_dir, "best.pt"),
    ]
    for path in candidates:
        if not os.path.isfile(path):
            continue
        try:
            checkpoint = torch.load(path, map_location="cpu")
            optimizer = checkpoint.get("optimizer_state_dict", {})
            groups = optimizer.get("param_groups", [])
            learning_rates = sorted(
                set(float(group["lr"]) for group in groups if "lr" in group)
            )
            return {
                "file": os.path.basename(path),
                "episode": checkpoint.get("episode"),
                "timestep": checkpoint.get("timestep"),
                "updates": checkpoint.get("updates"),
                "lr": learning_rates,
                "buffer_empty": not any(
                    len(values) for values in checkpoint.get("buffer", {}).values()
                ),
            }
        except Exception as error:
            return {"file": os.path.basename(path), "error": str(error)}
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs_root")
    parser.add_argument("--camera-only", action="store_true")
    parser.add_argument("--path-contains", action="append", default=[])
    args = parser.parse_args()

    rows = []
    for root, _, files in os.walk(args.runs_root):
        if "run_manifest.json" not in files:
            continue
        if args.path_contains and not any(
            needle in root for needle in args.path_contains
        ):
            continue
        manifest = load_json(os.path.join(root, "run_manifest.json"))
        if not manifest or manifest.get("town") != "Town07":
            continue
        camera = manifest.get("camera_preprocessing")
        if args.camera_only and camera != (
            "carla-bgra-bytes-to-rgb-uint8-hwc+"
            "rgb-hwc-to-float32-chw-div255-v1"
        ):
            continue
        run_args = manifest.get("arguments", {})
        mismatches = {}
        for name, expected in PAPER_ARGUMENTS.items():
            actual = run_args.get(name, "<missing>")
            if actual != expected:
                mismatches[name] = [actual, expected]
        if run_args.get("resume") is not None:
            mismatches["resume"] = ["set", None]
        if run_args.get("initial_policy") is not None:
            mismatches["initial_policy"] = ["set", None]
        if int(run_args.get("total_timesteps", 0) or 0) < 2000000:
            mismatches["total_timesteps"] = [
                run_args.get("total_timesteps"), 2000000
            ]

        metrics = load_json(os.path.join(root, "episode_metrics.json")) or []
        last_metric = metrics[-1] if metrics else {}
        rows.append({
            "path": root,
            "mismatch_count": len(mismatches),
            "mismatches": mismatches,
            "camera": camera,
            "observation": manifest.get("observation_semantics"),
            "temporal": manifest.get("temporal_semantics"),
            "route_sha": manifest.get("route_sha256"),
            "revision": manifest.get("revision"),
            "last_metric": {
                "episode": last_metric.get("episode"),
                "timestep": last_metric.get("timestep"),
            },
            "checkpoint": checkpoint_summary(root),
        })

    rows.sort(key=lambda row: (row["mismatch_count"], row["path"]))
    print("runs={}".format(len(rows)))
    for row in rows:
        print("\nPATH={}".format(row["path"]))
        print("MISMATCH_COUNT={} MISMATCHES={}".format(
            row["mismatch_count"], row["mismatches"]
        ))
        print("CAMERA={}".format(row["camera"]))
        print("OBS={}".format(row["observation"]))
        print("TEMPORAL={}".format(row["temporal"]))
        print("ROUTE_SHA={}".format(row["route_sha"]))
        print("REVISION={}".format(row["revision"]))
        print("LAST_METRIC={}".format(row["last_metric"]))
        print("CHECKPOINT={}".format(row["checkpoint"]))


if __name__ == "__main__":
    main()
