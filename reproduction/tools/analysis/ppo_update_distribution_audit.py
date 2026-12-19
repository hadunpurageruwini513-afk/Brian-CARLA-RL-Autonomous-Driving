import argparse
import json
import statistics


def percent(numerator, denominator):
    return 100.0 * numerator / denominator if denominator else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("metrics_file")
    parser.add_argument("--start-episode", type=int, required=True)
    parser.add_argument("--end-episode", type=int, required=True)
    parser.add_argument("--episodes-per-update", type=int, default=10)
    parser.add_argument("--progress-reward-scale", type=float, default=5.0)
    args = parser.parse_args()

    with open(args.metrics_file) as handle:
        records = json.load(handle)
    records = [
        record for record in records
        if args.start_episode <= int(record["episode"]) <= args.end_episode
    ]
    records.sort(key=lambda record: int(record["episode"]))

    print(
        "episodes={} range={}..{}".format(
            len(records),
            records[0]["episode"] if records else None,
            records[-1]["episode"] if records else None,
        )
    )
    all_start_zero = []
    for offset in range(0, len(records), args.episodes_per_update):
        group = records[offset:offset + args.episodes_per_update]
        if not group:
            continue
        total_steps = sum(int(record["steps"]) for record in group)
        ordered_steps = sorted(
            (int(record["steps"]) for record in group), reverse=True
        )
        start_zero = [
            record for record in group
            if int(record["episode_start_waypoint_index"]) == 0
        ]
        all_start_zero.extend(start_zero)
        start_zero_steps = sum(int(record["steps"]) for record in start_zero)
        deltas = [
            max(
                0,
                int(record["current_waypoint_index"])
                - int(record["episode_start_waypoint_index"]),
            )
            for record in group
        ]
        progress_reward = args.progress_reward_scale * sum(deltas)
        total_reward = sum(float(record["reward"]) for record in group)
        start_buckets = sorted(
            set(int(record["episode_start_waypoint_index"]) for record in group)
        )
        print(
            "update_episodes={}..{} steps={} start0_count={} start0_step_pct={:.1f} "
            "longest_step_pct={:.1f} top2_step_pct={:.1f} progress_reward_est={:.1f} "
            "progress_over_total_return_pct={:.1f} starts={} deltas={} reasons={}".format(
                group[0]["episode"],
                group[-1]["episode"],
                total_steps,
                len(start_zero),
                percent(start_zero_steps, total_steps),
                percent(ordered_steps[0], total_steps),
                percent(sum(ordered_steps[:2]), total_steps),
                progress_reward,
                percent(progress_reward, total_reward),
                start_buckets,
                deltas,
                [record["termination_reason"] for record in group],
            )
        )

    if all_start_zero:
        start_zero_deltas = [
            max(
                0,
                int(record["current_waypoint_index"])
                - int(record["episode_start_waypoint_index"]),
            )
            for record in all_start_zero
        ]
        print(
            "start0 episodes={} deltas={} mean={:.1f} median={:.1f} max={}".format(
                [record["episode"] for record in all_start_zero],
                start_zero_deltas,
                statistics.mean(start_zero_deltas),
                statistics.median(start_zero_deltas),
                max(start_zero_deltas),
            )
        )


if __name__ == "__main__":
    main()
