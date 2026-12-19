#!/usr/bin/env python3
"""Structured, no-video evaluation for either reproduction worktree."""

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


def atomic_json_write(value, path):
    temporary = path + ".tmp"
    with open(temporary, "w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def cleanup_environment(env):
    try:
        for sensor in list(getattr(env, "sensor_list", [])):
            try:
                sensor.destroy()
            except Exception:
                pass
        for actor in list(getattr(env, "actor_list", [])):
            try:
                actor.destroy()
            except Exception:
                pass
        walker_ids = list(getattr(env, "walker_list", []))
        if walker_ids:
            for actor in env.world.get_actors(walker_ids):
                try:
                    actor.destroy()
                except Exception:
                    pass
    except Exception:
        pass


def termination_reason(env, reward, route_target):
    if getattr(env, "current_waypoint_index", 0) >= route_target:
        return "route_complete"
    if len(getattr(env, "collision_history", [])) != 0:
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--town", required=True, choices=["Town02", "Town07"])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--episode-length", type=int, default=7500)
    parser.add_argument("--action-std", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--track", required=True, choices=["source-faithful", "paper-protocol"]
    )
    args = parser.parse_args()

    project_root = os.path.abspath(args.project_root)
    os.chdir(project_root)
    sys.path.insert(0, project_root)
    from encoder_init import EncodeState
    from networks.on_policy.ppo.agent import PPOAgent
    from parameters import LATENT_DIM
    from simulation.connection import ClientConnection
    from simulation.environment import CarlaEnvironment

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    client, world = ClientConnection(args.town).setup()
    env = CarlaEnvironment(client, world, args.town, checkpoint_frequency=None)
    encoder = EncodeState(LATENT_DIM)
    agent = PPOAgent(args.town, args.action_std)
    state = torch.load(args.checkpoint, map_location="cpu")
    agent.old_policy.load_state_dict(state, strict=True)
    agent.policy.load_state_dict(state, strict=True)
    agent.old_policy.eval()
    agent.policy.eval()
    for parameter in agent.old_policy.parameters():
        parameter.requires_grad = False

    run_started = time.time()
    result = {
        "format": "carla-author-policy-evaluation-v1",
        "track": args.track,
        "town": args.town,
        "seed": args.seed,
        "episodes_requested": args.episodes,
        "episode_length_limit": args.episode_length,
        "checkpoint": os.path.abspath(args.checkpoint),
        "checkpoint_sha256": sha256(args.checkpoint),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "client_version": client.get_client_version(),
        "server_version": client.get_server_version(),
        "video_recording": False,
        "episodes": [],
    }
    atomic_json_write(result, args.output)

    try:
        for episode_index in range(args.episodes):
            observation = env.reset()
            if observation is None:
                raise RuntimeError("environment reset returned None")
            observation = encoder.process(observation)
            snapshot_start = world.get_snapshot()
            episode_started = time.time()
            total_reward = 0.0
            done = False
            info = [0.0, 0.0]
            last_reward = 0.0
            steps = 0
            for _ in range(args.episode_length):
                action = agent.get_action(observation, train=False)
                observation, reward, done, info = env.step(action)
                last_reward = float(reward)
                total_reward += last_reward
                steps += 1
                if observation is None:
                    raise RuntimeError("environment step returned None")
                if done:
                    break
                observation = encoder.process(observation)
            snapshot_end = world.get_snapshot()
            route_laps = int(getattr(env, "route_laps", 1))
            route_size = len(env.route_waypoints)
            route_target = route_laps * route_size - 2
            current_index = int(env.current_waypoint_index)
            reason = (
                termination_reason(env, last_reward, route_target)
                if done
                else "episode_length_limit"
            )
            wall_seconds = time.time() - episode_started
            episode_record = {
                "episode": episode_index + 1,
                "steps": steps,
                "reward": total_reward,
                "done": bool(done),
                "termination_reason": reason,
                "route_waypoints": route_size,
                "route_laps": route_laps,
                "current_waypoint_index": current_index,
                "route_target_index": route_target,
                "route_completion": min(max(current_index / float(route_target), 0.0), 1.0),
                "distance_covered_source_metric": float(info[0]),
                "center_lane_deviation": float(info[1]),
                "wall_seconds": wall_seconds,
                "control_frequency_hz": steps / wall_seconds if wall_seconds else 0.0,
                "simulation_start_frame": int(snapshot_start.frame),
                "simulation_end_frame": int(snapshot_end.frame),
                "simulation_elapsed_seconds": float(
                    snapshot_end.timestamp.elapsed_seconds
                    - snapshot_start.timestamp.elapsed_seconds
                ),
            }
            result["episodes"].append(episode_record)
            atomic_json_write(result, args.output)
            print(
                "EVAL_EPISODE track={} town={} episode={} reward={:.3f} "
                "completion={:.4f} reason={} steps={}".format(
                    args.track,
                    args.town,
                    episode_index + 1,
                    total_reward,
                    episode_record["route_completion"],
                    reason,
                    steps,
                ),
                flush=True,
            )
    finally:
        cleanup_environment(env)

    episodes = result["episodes"]
    result["summary"] = {
        "episodes": len(episodes),
        "successes": sum(
            1 for episode in episodes if episode["termination_reason"] == "route_complete"
        ),
        "mean_reward": float(np.mean([episode["reward"] for episode in episodes])),
        "mean_route_completion": float(
            np.mean([episode["route_completion"] for episode in episodes])
        ),
        "mean_center_lane_deviation": float(
            np.mean([episode["center_lane_deviation"] for episode in episodes])
        ),
        "wall_seconds": time.time() - run_started,
    }
    atomic_json_write(result, args.output)
    print("AUTHOR_POLICY_EVALUATION_COMPLETE {}".format(args.output), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
