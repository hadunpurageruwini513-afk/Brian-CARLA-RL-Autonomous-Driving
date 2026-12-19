#!/usr/bin/env python3
"""Deterministic-actor, no-video evaluation for camera-correct PPO checkpoints."""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time

import numpy as np
import torch


EXPECTED_FORMAT = "paper-protocol-ppo-v4"
EXPECTED_OBSERVATION_SEMANTICS = (
    "applied_throttle,velocity,applied_steer,normalized_distance,signed_normalized_angle"
)
EXPECTED_CAMERA_PREPROCESSING = (
    "carla-bgra-bytes-to-rgb-uint8-hwc+rgb-hwc-to-float32-chw-div255-v1"
)
EXPECTED_TEMPORAL_SEMANTICS = (
    "latest-only-camera+action-then-strict-new-frame+post-frame-state-reward-v1"
)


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


def git_revision(project_root):
    try:
        return subprocess.check_output(
            ["git", "-C", project_root, "rev-parse", "HEAD"],
            universal_newlines=True,
            stderr=subprocess.STDOUT,
        ).strip()
    except Exception:
        return None


def validate_checkpoint(checkpoint):
    if checkpoint.get("format") != EXPECTED_FORMAT:
        raise ValueError(
            "evaluation requires a {} checkpoint".format(EXPECTED_FORMAT)
        )
    if checkpoint.get("observation_semantics") != EXPECTED_OBSERVATION_SEMANTICS:
        raise ValueError("checkpoint observation semantics are incompatible")
    if checkpoint.get("camera_preprocessing") != EXPECTED_CAMERA_PREPROCESSING:
        raise ValueError("checkpoint camera preprocessing is incompatible")
    if checkpoint.get("temporal_semantics") != EXPECTED_TEMPORAL_SEMANTICS:
        raise ValueError("checkpoint temporal semantics are incompatible")
    if checkpoint.get("environment", {}).get("town") != "Town07":
        raise ValueError("evaluation checkpoint must be trained for Town07")
    for key in ("policy_state_dict", "old_policy_state_dict", "arguments"):
        if key not in checkpoint:
            raise ValueError("checkpoint is missing {}".format(key))


def policy_state(checkpoint):
    validate_checkpoint(checkpoint)
    return checkpoint["old_policy_state_dict"]


def cleanup_environment(env):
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
        for actor in targets:
            if actor.type_id == "controller.ai.walker":
                try:
                    actor.stop()
                except Exception:
                    pass
            elif actor.type_id.startswith("sensor.") and hasattr(actor, "stop"):
                try:
                    actor.stop()
                except Exception:
                    pass
        if targets:
            carla = __import__("carla")
            client.apply_batch(
                [carla.command.DestroyActor(actor.id) for actor in targets]
            )
            time.sleep(0.2)
        for name in ("sensor_list", "actor_list", "walker_list"):
            values = getattr(env, name, None)
            if hasattr(values, "clear"):
                values.clear()
    except Exception:
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--route-file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--episode-length", type=int, default=200000)
    parser.add_argument("--max-simulation-seconds", type=float, default=900.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.episodes <= 0 or args.episode_length <= 0:
        raise ValueError("episodes and episode length must be positive")
    if args.max_simulation_seconds <= 0:
        raise ValueError("maximum simulation seconds must be positive")

    project_root = os.path.abspath(args.project_root)
    checkpoint_path = os.path.abspath(args.checkpoint)
    route_file = os.path.abspath(args.route_file)
    output = os.path.abspath(args.output)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    validate_checkpoint(checkpoint)
    if checkpoint["route_sha256"] != sha256(route_file):
        raise ValueError("route file differs from the training checkpoint")
    route_laps = int(checkpoint["environment"]["route_laps"])
    terminal_penalty = float(checkpoint["arguments"]["terminal_penalty"])

    os.environ["CARLA_PAPER_PROTOCOL"] = "1"
    os.environ["CARLA_NUMBER_OF_PEDESTRIANS"] = "0"
    os.environ["CARLA_NUMBER_OF_VEHICLES"] = "0"
    os.environ["CARLA_VISUAL_DISPLAY"] = "0"
    os.environ["CARLA_ROUTE_LAPS"] = str(route_laps)
    os.environ["CARLA_ROUTE_FILE"] = route_file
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

    client, world = ClientConnection("Town07").setup()
    if bool(world.get_settings().synchronous_mode):
        raise RuntimeError("paper protocol evaluation requires asynchronous CARLA")
    env = CarlaEnvironment(
        client,
        world,
        "Town07",
        checkpoint_frequency=None,
        progress_reward_scale=0.0,
        terminal_penalty=terminal_penalty,
        max_simulation_seconds=args.max_simulation_seconds,
    )
    encoder = EncodeState(LATENT_DIM)
    action_std = float(checkpoint["action_std"])
    agent = PPOAgent("Town07", action_std)
    agent.old_policy.load_state_dict(policy_state(checkpoint), strict=True)
    agent.policy.load_state_dict(checkpoint["policy_state_dict"], strict=True)
    agent.old_policy.eval()
    agent.policy.eval()
    for parameter in agent.old_policy.parameters():
        parameter.requires_grad = False

    model_path = os.path.join(project_root, "autoencoder", "model", "var_encoder_model.pth")
    result = {
        "format": "paper-protocol-town07-evaluation-v4",
        "project_root": project_root,
        "revision": git_revision(project_root),
        "checkpoint": checkpoint_path,
        "checkpoint_sha256": sha256(checkpoint_path),
        "checkpoint_timestep": int(checkpoint["timestep"]),
        "checkpoint_episode": int(checkpoint["episode"]),
        "checkpoint_updates": int(checkpoint["updates"]),
        "checkpoint_selection_quality": checkpoint.get("selection_quality"),
        "observation_semantics": EXPECTED_OBSERVATION_SEMANTICS,
        "camera_preprocessing": EXPECTED_CAMERA_PREPROCESSING,
        "temporal_semantics": EXPECTED_TEMPORAL_SEMANTICS,
        "actor_action": "mean",
        "vae_latent": "seeded_reparameterized_sample",
        "vae_encoder": os.path.realpath(model_path),
        "vae_encoder_sha256": sha256(model_path),
        "town": "Town07",
        "route_file": route_file,
        "route_sha256": sha256(route_file),
        "route_laps": route_laps,
        "seed": args.seed,
        "episodes_requested": args.episodes,
        "episode_step_safety_limit": args.episode_length,
        "max_simulation_seconds": args.max_simulation_seconds,
        "evaluation_progress_reward_scale": 0.0,
        "video_recording": False,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "client_version": client.get_client_version(),
        "server_version": client.get_server_version(),
        "synchronous_mode": bool(world.get_settings().synchronous_mode),
        "episodes": [],
    }
    atomic_json_write(result, output)
    run_started = time.time()
    try:
        for episode_index in range(args.episodes):
            env.fresh_start = True
            env.checkpoint_waypoint_index = 0
            env.current_waypoint_index = 0
            observation = env.reset()
            if observation is None:
                raise RuntimeError("environment reset returned None")
            with torch.no_grad():
                observation = encoder.process(observation)
            snapshot_start = world.get_snapshot()
            episode_started = time.time()
            total_reward = 0.0
            done = False
            info = [0.0, 0.0]
            steps = 0
            for _ in range(args.episode_length):
                action = agent.get_action(observation, train=False)
                transition = env.step(action)
                if transition is None:
                    raise RuntimeError("environment step failed without a transition")
                next_observation, reward, done, info = transition
                total_reward += float(reward)
                steps += 1
                if done:
                    break
                with torch.no_grad():
                    observation = encoder.process(next_observation)
            snapshot_end = world.get_snapshot()
            route_size = len(env.route_waypoints)
            route_target = route_laps * route_size - 2
            current_index = int(env.current_waypoint_index)
            reason = (
                getattr(env, "termination_reason", None) or "unknown"
                if done
                else "episode_step_safety_limit"
            )
            wall_seconds = time.time() - episode_started
            record = {
                "episode": episode_index + 1,
                "steps": steps,
                "reward": total_reward,
                "done": bool(done),
                "termination_reason": reason,
                "current_waypoint_index": current_index,
                "route_target_index": route_target,
                "route_completion": min(
                    max(current_index / float(route_target), 0.0), 1.0
                ),
                "center_lane_deviation": float(info[1]),
                "distance_covered_source_metric": float(info[0]),
                "wall_seconds": wall_seconds,
                "control_frequency_hz": steps / wall_seconds if wall_seconds else 0.0,
                "simulation_start_frame": int(snapshot_start.frame),
                "simulation_end_frame": int(snapshot_end.frame),
                "simulation_elapsed_seconds": float(
                    snapshot_end.timestamp.elapsed_seconds
                    - snapshot_start.timestamp.elapsed_seconds
                ),
            }
            result["episodes"].append(record)
            atomic_json_write(result, output)
            print(
                "PAPER_EVAL_EPISODE episode={} reward={:.3f} completion={:.4f} "
                "waypoint={} reason={} steps={}".format(
                    record["episode"],
                    record["reward"],
                    record["route_completion"],
                    current_index,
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
            record["termination_reason"] == "route_complete" for record in episodes
        ),
        "success_rate": sum(
            record["termination_reason"] == "route_complete" for record in episodes
        ) / float(len(episodes)),
        "mean_reward": float(np.mean([record["reward"] for record in episodes])),
        "mean_route_completion": float(
            np.mean([record["route_completion"] for record in episodes])
        ),
        "median_route_completion": float(
            np.median([record["route_completion"] for record in episodes])
        ),
        "min_route_completion": float(
            np.min([record["route_completion"] for record in episodes])
        ),
        "max_route_completion": float(
            np.max([record["route_completion"] for record in episodes])
        ),
        "max_waypoint_index": int(
            max(record["current_waypoint_index"] for record in episodes)
        ),
        "mean_center_lane_deviation": float(
            np.mean([record["center_lane_deviation"] for record in episodes])
        ),
        "wall_seconds": time.time() - run_started,
    }
    atomic_json_write(result, output)
    print("PAPER_TOWN07_EVALUATION_COMPLETE {}".format(output), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
