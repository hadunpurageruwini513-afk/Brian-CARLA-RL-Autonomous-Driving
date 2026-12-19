"""Check the published Town07 records offline. Never loads Python pickles."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
from statistics import mean, pstdev
import sys
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "reproduction_artifacts"
ROUTE = ROOT / "a0_modern/reproduction/routes/route-cycles.json"
FORMAL = "a0_modern_formal_seed0"
EVALUATIONS = ("a0_modern_baseline", "a0_modern_v2_lap")


def require(ok, context):
    if not ok:
        raise ValueError(str(context))


def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(block)
    return h.hexdigest()


def file_hash(path):
    with path.open("rb") as f:
        return digest(f)


def unique_pairs(pairs):
    data = dict(pairs)
    require(len(data) == len(pairs), "duplicate JSON key")
    return data


def read(path):
    obj = json.loads(path.read_bytes(), object_pairs_hook=unique_pairs)
    verify_finite(obj, path)
    return obj


def verify_finite(obj, path):
    if isinstance(obj, float):
        require(math.isfinite(obj), f"{path} contains a nonfinite value")
    elif isinstance(obj, (dict, list)):
        for value in (obj.values() if isinstance(obj, dict) else obj):
            verify_finite(value, path)


def close(actual, expected, label):
    require(math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-10), label)


def check_clock(row, key):
    require(row["steps"] > 0 and row["wall_seconds"] > 0, key)
    close(row["control_frequency_hz"], row["steps"] / row["wall_seconds"], key)


def check_training(folder, route_sha, target, checkpoints):
    config = read(folder / "run_manifest.json")
    args = config["arguments"]
    require(config["town"] == "Town07" and config["route_sha256"] == route_sha, folder)
    require(args["seed"] == 0 and args["route_laps"] == 3, folder)
    rows = read(folder / "episode_metrics.json")
    log = (folder / "train.log").read_text(encoding="utf-8")
    entries, repeats = {}, []
    for line in log.splitlines():
        if not line.startswith("TRAIN_EPISODE "):
            continue
        record = dict(item.split("=", 1) for item in line.split()[1:])
        episode = int(record["episode"])
        if episode in entries:
            repeats.append(episode)
        entries[episode] = record
    interrupted = folder.name == FORMAL
    require(repeats == ([751, 752] if interrupted else []), f"Unexpected retries in {folder}")
    require(set(entries) == set(range(1, len(rows) + 1)), folder)
    timestep = 0
    for n, row in enumerate(rows, 1):
        key = f"{folder.name} episode {n}"
        check_clock(row, key)
        event = entries[n]
        timestep += row["steps"]
        require(row["episode"] == n and row["timestep"] == int(event["timestep"]) == timestep, key)
        require(event["reason"] == row["termination_reason"] and event["town"] == "Town07", key)
        require(float(event["reward"]) == float(f"{row['reward']:.3f}"), key)
        start, end = row["episode_start_waypoint_index"], row["current_waypoint_index"]
        require(start == int(event["start_waypoint"]) and 0 <= start <= end <= target, key)
        require(row["route_target_index"] == target, key)
        close(row["distance_covered_source_metric"], end - start, key)
        close(row["route_completion"], end / target, key)
        require(float(event["completion"]) == float(f"{row['route_completion']:.4f}"), key)
        close(row["mean_reward_last_5"], mean(r["reward"] for r in rows[max(0, n-5):n]), key)

    for name, ref in checkpoints.items():
        if (ROOT / name).parent != folder:
            continue
        n = ref["episode"]
        require(0 < n <= len(rows) and rows[n-1]["timestep"] == ref["timestep"], name)
        require(n == ref["updates"] * args["episodes_per_update"], name)
    last = checkpoints[f"reproduction_artifacts/{folder.name}/latest.pt"]
    if interrupted:
        require("RuntimeError: environment step failed" in log and last["episode"] == len(rows)-1, folder)
    else:
        require("PAPER_PROTOCOL_TRAINING_TARGET_REACHED" in log and last["episode"] == len(rows), folder)
    return rows, args["output_dir"]


def check_eval(obj, policy_sha, output, route_sha, target):
    rows = obj["episodes"]
    require(obj["checkpoint"] == output + "/best.pt" and obj["checkpoint_sha256"] == policy_sha, output)
    require(obj["town"] == "Town07" and obj["route_sha256"] == route_sha, output)
    require(obj["episodes_count"] == len(rows) == 10 and obj["seed_range"] == [1000, 1009], output)
    for n, row in enumerate(rows, 1):
        label = f"{output} eval {n}"
        require(row["episode"] == n and row["seed"] == 999 + n, label)
        check_clock(row, label)
        require(0 <= row["waypoint_reached"] <= target and row["center_lane_deviation"] >= 0, label)
        close(row["route_completion"], row["waypoint_reached"] / target, label)
    for field, prefix in (("reward", "reward"), ("waypoint_reached", "waypoint"),
                          ("route_completion", "completion"), ("center_lane_deviation", "center_lane_deviation")):
        values = [row[field] for row in rows]
        for stat, func in (("mean", mean), ("std", pstdev), ("max", max), ("min", min)):
            metric = f"{prefix}_{stat}"
            if stat in ("mean", "std") or metric in obj:
                close(obj[metric], func(values), f"{output} {metric}")
    reasons = Counter(r["termination_reason"] for r in rows)
    require(obj["termination_distribution"] == reasons, output)
    close(obj["success_rate"], reasons["route_complete"] / len(rows), output)
    return f"{len(rows)} episodes, WP {obj['waypoint_mean']:.1f}, progress {obj['completion_mean']:.2%}, " \
           f"reward {obj['reward_mean']:.2f}, deviation {obj['center_lane_deviation_mean']:.4f}, {dict(reasons)}"


def check_packages(packages, assets_dir):
    expected = "".join(f"{v['sha256']}  {k}\n" for k, v in sorted(packages.items()))
    require((ROOT / "SHA256SUMS").read_text(encoding="utf-8") == expected, "SHA256SUMS mismatch")
    members = {}
    for name, pack in packages.items():
        for key, sha in pack["members"].items():
            require(key not in members and sha not in members.values(), f"duplicate member {key}")
            members[key] = sha
            path = ROOT / key
            if path.exists():
                require(file_hash(path) == sha, f"unpacked file mismatch {path}")
        if assets_dir is None:
            continue
        path = assets_dir / name
        require(file_hash(path) == pack["sha256"], path)
        with ZipFile(path) as archive:
            require(sorted(archive.namelist()) == sorted(pack["members"]), f"unexpected entries in {name}")
            for key, sha in pack["members"].items():
                with archive.open(key) as stream:
                    require(digest(stream) == sha, key)
    if assets_dir:
        print(f"Release bytes checked: {len(packages)} ZIPs, {len(members)} unique members.")
    else:
        print("Local records and manifest only. ZIP files not checked. Pass --assets-dir for release verification.")
    return members


def check_demo(path, obj, members, checkpoints, outputs):
    prefix = path.parent.relative_to(ROOT).as_posix()
    media = prefix + "/" + PurePosixPath(obj["output_gif"]).name
    require(obj["town"] == "Town07" and obj["role"].startswith("demo-only"), path)
    require(members[media] == obj["gif_sha256"] and obj["gif_bytes"] > 0, path)
    require(obj["frames_retained"] > 0 and
            obj["frames_retained"] + obj["frames_dropped_by_bound"] == obj["camera_callbacks"], path)
    if path.parent.name in outputs:
        checkpoint = prefix + "/best.pt"
        require(obj["checkpoint"] == outputs[path.parent.name] + "/best.pt", path)
        for field in ("episode", "timestep", "updates"):
            require(obj["checkpoint_" + field] == checkpoints[checkpoint][field], path)
    else:
        checkpoint = "preTrained_models/ppo/Town07/ppo_policy_10_.pth"
        require(obj["checkpoint"].endswith("/" + checkpoint), path)
    require(members[checkpoint] == obj["checkpoint_sha256"], path)
    return media


def audit(assets_dir=None):
    spec = read(ROOT / "docs/evidence.json")
    pinned = spec["records"]
    actual = {f.relative_to(ROOT).as_posix() for f in DATA.rglob("*")
              if f.is_file() and f.suffix.lower() in {".json", ".txt", ".log", ".csv"}}
    require(actual == set(pinned), f"archive mismatch {actual ^ set(pinned)}")
    for name, sha in pinned.items():
        require(file_hash(ROOT / name) == sha, f"record changed {name}")
    route_sha = file_hash(ROUTE)
    require(route_sha == spec["route_sha256"], "route hash")
    waypoints = read(ROUTE)["towns"]["Town07"]["cycle"]["waypoints"]
    target = len(waypoints) * 3 - 2
    require(target == 3448, "route length")
    for plan in ROUTE.parents[1].glob("*curriculum*.json"):
        require(read(plan)["route_sha256"] == route_sha, plan)
    require(read(ROUTE.parents[1] / "manual_balance_from_ep180_v1.json")["route_sha256"] == route_sha,
            "balance plan")
    for path in DATA.rglob("route-cycles.json"):
        require(file_hash(path) == route_sha, path)

    members = check_packages(spec["packages"], assets_dir)
    checkpoints = spec["checkpoints"]
    require(set(checkpoints) == {k for k in members if k.endswith(".pt")}, "checkpoint inventory")
    outputs = {}
    for path in sorted(DATA.rglob("episode_metrics.json")):
        rows, output = check_training(path.parent, route_sha, target, checkpoints)
        name = path.parent.name
        outputs[name] = output
        suffix = " [interrupted, latest.pt covers 910]" if name == FORMAL else ""
        print(f"Train {name}: {len(rows)} rows, {rows[-1]['timestep']} steps{suffix}")

    evaluations = sorted(DATA.rglob("eval_results.json"))
    require(tuple(p.parent.name for p in evaluations) == EVALUATIONS, "unexpected evaluations")
    require(len({file_hash(p) for p in evaluations}) == len(evaluations), "duplicate evaluations")
    for path in evaluations:
        name = path.parent.name
        policy = members[f"reproduction_artifacts/{name}/best.pt"]
        print(f"Eval {name}: " + check_eval(read(path), policy, outputs[name], route_sha, target))

    demos = sorted(DATA.rglob("*demo.json"))
    gifs = [check_demo(p, read(p), members, checkpoints, outputs) for p in demos]
    require(len(gifs) == len(set(gifs)) == 5, "duplicate or missing videos")
    require(set(gifs) == {k for k in members if k.endswith(".gif")}, "unmatched videos")
    print(f"Checked {len(pinned)} source files and {len(gifs)} demo associations. No simulator run.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", type=Path, help="directory with the five published ZIPs")
    try:
        audit(parser.parse_args().assets_dir)
    except (ValueError, KeyError, IndexError, TypeError, OSError, BadZipFile) as exc:
        sys.exit(f"Audit failed: {exc}")
