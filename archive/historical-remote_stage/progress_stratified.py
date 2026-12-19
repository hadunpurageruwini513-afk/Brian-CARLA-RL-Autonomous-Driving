#!/root/autodl-tmp/carla-repro/envs/carla098-py37/bin/python3.7
import json
import os
import statistics

import torch


run = os.path.dirname(os.path.abspath(__file__))
base_episode = 6630
metrics_path = os.path.join(run, "episode_metrics.json")
checkpoint_path = os.path.join(run, "latest.pt")
if not os.path.exists(checkpoint_path):
    checkpoint_path = os.path.join(
        run, "resume-source-episode6630-timestep2162973.pt"
    )
rows = []
if os.path.exists(metrics_path):
    with open(metrics_path, "r") as handle:
        rows = [
            row
            for row in json.load(handle)
            if int(row.get("episode", 0)) > base_episode
        ]
checkpoint = torch.load(checkpoint_path, map_location="cpu")
buffer_lengths = {
    name: len(values) for name, values in checkpoint.get("buffer", {}).items()
}
print(
    "checkpoint episode=%s timestep=%s updates=%s new_episodes=%s action_std=%s "
    "frontier=%s spacing=%s buffer=%s"
    % (
        checkpoint.get("episode"),
        checkpoint.get("timestep"),
        checkpoint.get("updates"),
        len(rows),
        checkpoint.get("action_std"),
        checkpoint.get("environment", {}).get("checkpoint_waypoint_index"),
        checkpoint.get("environment", {}).get("checkpoint_frequency"),
        buffer_lengths,
    )
)


def summarize(label, selected):
    if not selected:
        print("%s count=0" % label)
        return
    deltas = [float(row.get("distance_covered_source_metric", 0)) for row in selected]
    steps = [int(row.get("steps", 0)) for row in selected]
    reasons = {}
    for row in selected:
        reason = row.get("termination_reason")
        reasons[reason] = reasons.get(reason, 0) + 1
    print(
        "%s count=%s starts=%s mean_delta=%.1f median_delta=%.1f max_delta=%.0f "
        "mean_steps=%.1f reasons=%s"
        % (
            label,
            len(selected),
            sorted(
                set(
                    int(row.get("episode_start_waypoint_index", 0))
                    for row in selected
                )
            ),
            statistics.mean(deltas),
            statistics.median(deltas),
            max(deltas),
            statistics.mean(steps),
            reasons,
        )
    )


summarize("all", rows)
for stratum in ("start0", "history", "frontier"):
    selected = [row for row in rows if row.get("start_stratum") == stratum]
    summarize(stratum, selected)

recent = rows[-10:]
total_steps = float(sum(int(row.get("steps", 0)) for row in recent))
fractions = {}
for stratum in ("start0", "history", "frontier"):
    stratum_steps = sum(
        int(row.get("steps", 0))
        for row in recent
        if row.get("start_stratum") == stratum
    )
    fractions[stratum] = stratum_steps / total_steps if total_steps else 0.0
print("last10_timestep_fraction=%s" % fractions)
print(
    "recent="
    + str(
        [
            (
                int(row.get("episode", 0)),
                row.get("start_stratum"),
                int(row.get("episode_start_waypoint_index", 0)),
                int(row.get("distance_covered_source_metric", 0)),
                row.get("termination_reason"),
            )
            for row in rows[-10:]
        ]
    )
)
