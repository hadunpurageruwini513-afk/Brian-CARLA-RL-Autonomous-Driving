#!/usr/bin/env python3
import argparse
import json
import os


def atomic_json_write(value, path):
    temporary = path + ".tmp"
    with open(temporary, "w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def rank_key(record):
    summary = record["summary"]
    return (
        int(summary["successes"]),
        float(summary["mean_route_completion"]),
        float(summary["max_route_completion"]),
        float(summary["mean_reward"]),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    records = []
    for entry in sorted(os.scandir(os.path.abspath(args.root)), key=lambda item: item.name):
        if not entry.is_file() or not entry.name.endswith(".json"):
            continue
        with open(entry.path, "r") as handle:
            value = json.load(handle)
        if value.get("format") != "paper-protocol-town07-evaluation-v2":
            continue
        if "summary" not in value:
            continue
        records.append(
            {
                "name": os.path.splitext(entry.name)[0],
                "evaluation": entry.path,
                "checkpoint": value["checkpoint"],
                "checkpoint_sha256": value["checkpoint_sha256"],
                "checkpoint_timestep": value["checkpoint_timestep"],
                "summary": value["summary"],
            }
        )
    if not records:
        raise RuntimeError("no completed Town07 evaluation files found")
    ranking = sorted(records, key=rank_key, reverse=True)
    result = {
        "format": "paper-protocol-town07-evaluation-selection-v1",
        "best": ranking[0],
        "ranking": ranking,
    }
    atomic_json_write(result, os.path.abspath(args.output))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
