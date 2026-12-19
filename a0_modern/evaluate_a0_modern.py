#!/usr/bin/env python3
"""Evaluate a frozen A0-modern PPO checkpoint on Town07 start0 test episodes.

Protocol requirements:
- Strictly post-training standalone evaluation on non-overlapping test seeds
- deterministic=True (actor mean action)
- Frozen encoder in eval mode uses the latent mean (see autoencoder/encoder.py)
- Collects per-episode metrics: reward, waypoints, completion, termination reason, lane deviation
- Outputs structured JSON and markdown summary
"""

import argparse
import hashlib
import json
import os
import random
import sys
import time
import numpy as np
import torch


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(4 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def cleanup_environment(env):
    """Clean up alive sensors and vehicles safely."""
    try:
        world = getattr(env, "world", None)
        client = getattr(env, "client", None)
        if world is None or client is None:
            return
        target_ids = set()
        for name in ("sensor_list", "actor_list", "walker_list"):
            for value in list(getattr(env, name, [])):
                actor_id = getattr(value, "id", value)
                if actor_id is not None:
                    target_ids.add(int(actor_id))
        live = {int(actor.id): actor for actor in world.get_actors()}
        targets = [live[actor_id] for actor_id in sorted(target_ids) if actor_id in live]
        if targets:
            carla = __import__("carla")
            client.apply_batch([carla.command.DestroyActor(actor.id) for actor in targets])
            time.sleep(0.5)
        for name in ("sensor_list", "actor_list", "walker_list"):
            value = getattr(env, name, None)
            if hasattr(value, "clear"):
                value.clear()
    except Exception:
        pass


def termination_reason(env, reward, route_target):
    explicit = getattr(env, "termination_reason", None)
    if explicit:
        return explicit
    if getattr(env, "current_waypoint_index", 0) >= route_target:
        return "route_complete"
    if getattr(env, "collision_history", None):
        return "collision"
    if getattr(env, "distance_from_center", 0.0) > getattr(
        env, "max_distance_from_center", 3.0
    ):
        return "offroad"
    if getattr(env, "velocity", 0.0) > getattr(env, "max_speed", 25.0):
        return "overspeed"
    if getattr(env, "timesteps", 0) >= 7500:
        return "timeout"
    if reward <= -10 and getattr(env, "velocity", 0.0) < 1.0:
        return "stall"
    return "unknown"


def write_summary(
    output_json,
    checkpoint_path,
    args,
    route_file,
    enable_dual_stream,
    arbitration_gain,
    max_arbitration_alpha,
    enable_guardrail_clamp,
    episodes_data,
):
    rewards = [d["reward"] for d in episodes_data]
    waypoints = [d["waypoint_reached"] for d in episodes_data]
    completions = [d["route_completion"] for d in episodes_data]
    reasons = [d["termination_reason"] for d in episodes_data]
    deviations = [d["center_lane_deviation"] for d in episodes_data]
    clamp_triggers = [d["clamp_triggers"] for d in episodes_data]
    clamp_trigger_rates = [d["clamp_trigger_rate"] for d in episodes_data]

    reason_counts = {}
    for r in reasons:
        reason_counts[r] = reason_counts.get(r, 0) + 1

    summary = {
        "checkpoint": checkpoint_path,
        "checkpoint_sha256": sha256(checkpoint_path),
        "town": args.town,
        "route_file": route_file,
        "route_sha256": sha256(route_file),
        "enable_dual_stream": enable_dual_stream,
        "arbitration_gain": arbitration_gain,
        "max_arbitration_alpha": max_arbitration_alpha,
        "enable_guardrail_clamp": enable_guardrail_clamp,
        "episodes_count": len(episodes_data),
        "seed_range": [args.seed_start, args.seed_start + len(episodes_data) - 1],
        "reward_mean": float(np.mean(rewards)) if rewards else 0.0,
        "reward_std": float(np.std(rewards)) if rewards else 0.0,
        "reward_min": float(np.min(rewards)) if rewards else 0.0,
        "reward_max": float(np.max(rewards)) if rewards else 0.0,
        "waypoint_mean": float(np.mean(waypoints)) if waypoints else 0.0,
        "waypoint_std": float(np.std(waypoints)) if waypoints else 0.0,
        "waypoint_max": int(np.max(waypoints)) if waypoints else 0,
        "completion_mean": float(np.mean(completions)) if completions else 0.0,
        "completion_std": float(np.std(completions)) if completions else 0.0,
        "completion_max": float(np.max(completions)) if completions else 0.0,
        "center_lane_deviation_mean": float(np.mean(deviations)) if deviations else 0.0,
        "center_lane_deviation_std": float(np.std(deviations)) if deviations else 0.0,
        "clamp_triggers_mean": float(np.mean(clamp_triggers)) if clamp_triggers else 0.0,
        "clamp_trigger_rate_mean": float(np.mean(clamp_trigger_rates)) if clamp_trigger_rates else 0.0,
        "termination_distribution": reason_counts,
        "success_rate": float(reason_counts.get("route_complete", 0) / float(len(episodes_data))) if episodes_data else 0.0,
        "episodes": episodes_data,
    }

    with open(output_json, "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def checkpoint_argument(arguments, cli_value, name, default):
    """Prefer an explicit CLI value, then checkpoint metadata, then a safe default."""
    if cli_value is not None:
        return cli_value
    return arguments.get(name, default)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--town", default="Town07", choices=["Town02", "Town07"])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--route-file", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed-start", type=int, default=1000)
    parser.add_argument("--episode-length", type=int, default=7500)
    parser.add_argument("--route-laps", type=int, default=3)
    dual_stream_group = parser.add_mutually_exclusive_group()
    dual_stream_group.add_argument(
        "--enable-dual-stream", dest="enable_dual_stream", action="store_true"
    )
    dual_stream_group.add_argument(
        "--disable-dual-stream", dest="enable_dual_stream", action="store_false"
    )
    parser.set_defaults(enable_dual_stream=None)
    parser.add_argument("--arbitration-gain", type=float, default=None)
    parser.add_argument("--max-arbitration-alpha", type=float, default=None)
    guardrail_clamp_group = parser.add_mutually_exclusive_group()
    guardrail_clamp_group.add_argument(
        "--enable-guardrail-clamp",
        dest="enable_guardrail_clamp",
        action="store_true",
    )
    guardrail_clamp_group.add_argument(
        "--disable-guardrail-clamp",
        dest="enable_guardrail_clamp",
        action="store_false",
    )
    parser.set_defaults(enable_guardrail_clamp=None)
    args = parser.parse_args()

    project_root = os.path.abspath(args.project_root)
    checkpoint_path = os.path.abspath(args.checkpoint)
    route_file = os.path.abspath(args.route_file)
    output_json = os.path.abspath(args.output_json)
    os.makedirs(os.path.dirname(output_json), exist_ok=True)

    os.environ["CARLA_VISUAL_DISPLAY"] = "0"
    os.environ["CARLA_PAPER_PROTOCOL"] = "1"
    os.environ["CARLA_NUMBER_OF_VEHICLES"] = "0"
    os.environ["CARLA_NUMBER_OF_PEDESTRIANS"] = "0"
    os.environ["CARLA_ROUTE_LAPS"] = str(args.route_laps)
    os.environ["CARLA_ROUTE_FILE"] = route_file

    os.chdir(project_root)
    sys.path.insert(0, project_root)
    from encoder_init import EncodeState
    from networks.on_policy.ppo.agent import PPOAgent
    from parameters import LATENT_DIM
    from simulation.connection import ClientConnection
    from simulation.environment import CarlaEnvironment

    state = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(state, dict) and "old_policy_state_dict" in state:
        policy_state = state["policy_state_dict"]
        old_policy_state = state.get("old_policy_state_dict", policy_state)
        effective_action_std = float(state.get("action_std", 0.15))
        arguments = state.get("arguments") or {}
    else:
        policy_state = state
        old_policy_state = state
        effective_action_std = 0.15
        arguments = {}
    if not isinstance(arguments, dict):
        arguments = vars(arguments)

    enable_dual_stream = bool(
        checkpoint_argument(
            arguments, args.enable_dual_stream, "enable_dual_stream", False
        )
    )
    arbitration_gain = float(
        checkpoint_argument(
            arguments, args.arbitration_gain, "arbitration_gain", 1.5
        )
    )
    max_arbitration_alpha = float(
        checkpoint_argument(
            arguments,
            args.max_arbitration_alpha,
            "max_arbitration_alpha",
            0.8,
        )
    )
    enable_guardrail_clamp = bool(
        checkpoint_argument(
            arguments,
            args.enable_guardrail_clamp,
            "enable_guardrail_clamp",
            False,
        )
    )

    encoder = EncodeState(LATENT_DIM)
    agent = PPOAgent(args.town, effective_action_std)
    agent.old_policy.load_state_dict(old_policy_state, strict=True)
    agent.policy.load_state_dict(policy_state, strict=True)
    agent.old_policy.eval()
    agent.policy.eval()

    episodes_data = []
    if os.path.exists(output_json):
        try:
            with open(output_json, "r") as f:
                prev = json.load(f)
                if isinstance(prev, dict) and "episodes" in prev and len(prev["episodes"]) > 0:
                    if prev.get("checkpoint_sha256") == sha256(checkpoint_path):
                        episodes_data = prev["episodes"]
                        print(f"Resuming evaluation: found {len(episodes_data)} previously completed episodes", flush=True)
        except Exception:
            pass

    print(f"Starting post-training evaluation of {checkpoint_path}", flush=True)
    print(f"Episodes: {args.episodes}, Seed start: {args.seed_start}", flush=True)
    print(
        "Branch B controls: enable_dual_stream={} arbitration_gain={} "
        "max_arbitration_alpha={} enable_guardrail_clamp={}".format(
            enable_dual_stream,
            arbitration_gain,
            max_arbitration_alpha,
            enable_guardrail_clamp,
        ),
        flush=True,
    )

    for ep_idx in range(args.episodes):
        current_seed = args.seed_start + ep_idx
        completed_seeds = {d["seed"] for d in episodes_data}
        if current_seed in completed_seeds:
            print(f"Seed {current_seed} already completed in previous run, skipping.", flush=True)
            continue

        random.seed(current_seed)
        np.random.seed(current_seed)
        torch.manual_seed(current_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(current_seed)

        client, world = ClientConnection(args.town).setup()
        env = CarlaEnvironment(
            client,
            world,
            args.town,
            checkpoint_frequency=None,
            progress_reward_scale=float(arguments.get("progress_reward_scale", 5.0)),
            terminal_penalty=float(arguments.get("terminal_penalty", 10.0)),
            speed_margin_penalty_scale=float(arguments.get("speed_margin_penalty_scale", 0.0)),
            lane_deviation_penalty_scale=float(arguments.get("lane_deviation_penalty_scale", 0.0)),
            heading_error_penalty_scale=float(arguments.get("heading_error_penalty_scale", 0.0)),
            enable_dual_stream=enable_dual_stream,
            arbitration_gain=arbitration_gain,
            max_arbitration_alpha=max_arbitration_alpha,
            enable_guardrail_clamp=enable_guardrail_clamp,
        )

        try:
            observation = env.reset()
            if observation is None:
                for retry_i in range(3):
                    print(f"WARNING: env.reset() returned None, retrying ({retry_i+1}/3)...", flush=True)
                    time.sleep(1.0)
                    cleanup_environment(env)
                    observation = env.reset()
                    if observation is not None:
                        break
                if observation is None:
                    raise RuntimeError("env.reset() repeatedly returned None")
            observation = encoder.process(observation)

            reward_total = 0.0
            steps = 0
            start_wall = time.time()
            done = False
            last_reward = 0.0
            info = [0.0, 0.0]

            for _ in range(args.episode_length):
                action = agent.get_action(observation, train=False, deterministic=True)
                transition = env.step(action)
                if transition is None:
                    raise RuntimeError("env.step() returned None")
                next_observation, reward, done, info = transition
                last_reward = float(reward)
                reward_total += last_reward
                steps += 1
                if done:
                    break
                observation = encoder.process(next_observation)

            route_size = len(env.route_waypoints)
            route_target = args.route_laps * route_size - 2
            current_waypoint = int(env.current_waypoint_index)
            completion = min(max(current_waypoint / float(route_target), 0.0), 1.0)
            reason = termination_reason(env, last_reward, route_target)
            wall_time = time.time() - start_wall

            dev_val = float(info[1])
            if dev_val > 10.0 and steps > 0:
                dev_val = dev_val / steps

            record = {
                "episode": len(episodes_data) + 1,
                "seed": current_seed,
                "steps": steps,
                "reward": reward_total,
                "waypoint_reached": current_waypoint,
                "route_completion": completion,
                "termination_reason": reason,
                "center_lane_deviation": dev_val,
                "clamp_triggers": int(env.guardrail_clamp_triggers),
                "clamp_trigger_rate": float(env.guardrail_clamp_rate),
                "wall_seconds": wall_time,
                "control_frequency_hz": steps / wall_time if wall_time > 0 else 0.0,
            }
            episodes_data.append(record)
            write_summary(
                output_json,
                checkpoint_path,
                args,
                route_file,
                enable_dual_stream,
                arbitration_gain,
                max_arbitration_alpha,
                enable_guardrail_clamp,
                episodes_data,
            )
            print(
                f"EVAL_EPISODE {len(episodes_data)}/{args.episodes} | seed={current_seed} "
                f"steps={steps} reward={reward_total:.2f} wp={current_waypoint} "
                f"comp={completion:.4f} reason={reason}",
                flush=True,
            )
        finally:
            cleanup_environment(env)
            time.sleep(1.0)

    summary = write_summary(
        output_json,
        checkpoint_path,
        args,
        route_file,
        enable_dual_stream,
        arbitration_gain,
        max_arbitration_alpha,
        enable_guardrail_clamp,
        episodes_data,
    )
    print(f"Evaluation complete. Results saved to {output_json}", flush=True)
    print(
        f"Mean Reward: {summary['reward_mean']:.2f} +/- {summary['reward_std']:.2f} | "
        f"Mean Waypoint: {summary['waypoint_mean']:.1f} | Max Waypoint: {summary['waypoint_max']} | "
        f"Terminations: {summary['termination_distribution']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
