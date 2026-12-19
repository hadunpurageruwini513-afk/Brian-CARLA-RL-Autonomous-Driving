#!/usr/bin/env python3
"""Read-only per-segment progress summary for manual Town07 curriculum."""

import argparse
import collections
import json
import os
import statistics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    stage_path = os.path.join(args.output_dir, "stage-control.txt")
    metrics_path = os.path.join(args.output_dir, "episode_metrics.json")
    with open(stage_path, "r", encoding="utf-8") as handle:
        requested_stage = handle.read().strip()
    if not os.path.isfile(metrics_path):
        print("requested_stage={} metrics=pending".format(requested_stage))
        return
    with open(metrics_path, "r", encoding="utf-8") as handle:
        metrics = json.load(handle)
    if not metrics:
        print("requested_stage={} episodes=0".format(requested_stage))
        return
    last = metrics[-1]
    recent = metrics[-20:]
    weighted_deviation = lambda items: (
        sum(item["center_lane_deviation"] * item["steps"] for item in items)
        / max(sum(item["steps"] for item in items), 1)
    )
    print(
        "requested_stage={} last_recorded_stage={} completed_episodes={} recorded_sim_steps={}".format(
            requested_stage,
            last["curriculum_phase"],
            last["episode"],
            last["timestep"],
        )
    )
    print(
        "last_episode={} episode_steps={} reward={:.2f} center_deviation_mean_m={:.3f} reason={}".format(
            last["episode"],
            last["steps"],
            last["reward"],
            last["center_lane_deviation"],
            last["termination_reason"],
        )
    )
    print(
        "latest_{}_episodes reward_mean={:.2f} center_deviation_step_weighted_m={:.3f}".format(
            len(recent),
            statistics.mean(item["reward"] for item in recent),
            weighted_deviation(recent),
        )
    )
    print("reward_by_nonoverlapping_20_episode_windows:")
    print("  episodes       n   end_sim_steps   mean_reward   center_dev_m   status")
    for start in range(0, len(metrics), 20):
        window = metrics[start:start + 20]
        print(
            "  {:>4}-{:>4}      {:>2}   {:>13}   {:>11.2f}   {:>12.3f}   {}".format(
                window[0]["episode"],
                window[-1]["episode"],
                len(window),
                window[-1]["timestep"],
                statistics.mean(item["reward"] for item in window),
                weighted_deviation(window),
                "complete" if len(window) == 20 else "partial",
            )
        )
    print("per_segment_progress:")
    groups = collections.defaultdict(list)
    for record in metrics:
        key = (record["curriculum_phase"], record["curriculum_segment_name"])
        groups[key].append(record)
    for (stage, name), records in sorted(groups.items()):
        recent = records[-5:]
        passed = lambda items: sum(
            item["termination_reason"] in ("curriculum_segment_complete", "route_complete")
            for item in items
        )
        delta = lambda items: statistics.mean(
            item["current_waypoint_index"] - item["episode_start_waypoint_index"]
            for item in items
        )
        print(
            "{:<8} {:<28} passed={:>4}/{:<4} recent5={}/{} mean_delta={:>6.1f} recent_delta={:>6.1f} last_wp={}".format(
                stage,
                name,
                passed(records),
                len(records),
                passed(recent),
                len(recent),
                delta(records),
                delta(recent),
                records[-1]["current_waypoint_index"],
            )
        )


if __name__ == "__main__":
    main()
