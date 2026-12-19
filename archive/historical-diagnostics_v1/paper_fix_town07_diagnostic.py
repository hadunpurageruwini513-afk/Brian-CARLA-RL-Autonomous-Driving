#!/usr/bin/env python3
"""No-training Town07 trajectory diagnostic for camera-v3 PPO checkpoints."""

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time

import numpy as np
import torch


EXPECTED_FORMAT = "paper-protocol-ppo-v3"
EXPECTED_OBSERVATION_SEMANTICS = (
    "throttle,velocity,previous_steer,normalized_distance,signed_normalized_angle"
)
EXPECTED_CAMERA_PREPROCESSING = (
    "carla-bgra-bytes-to-rgb-uint8-hwc+rgb-hwc-to-float32-chw-div255-v1"
)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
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
        raise ValueError("diagnostic requires a {} checkpoint".format(EXPECTED_FORMAT))
    if checkpoint.get("observation_semantics") != EXPECTED_OBSERVATION_SEMANTICS:
        raise ValueError("checkpoint observation semantics are incompatible")
    if checkpoint.get("camera_preprocessing") != EXPECTED_CAMERA_PREPROCESSING:
        raise ValueError("checkpoint camera preprocessing is incompatible")
    if checkpoint.get("environment", {}).get("town") != "Town07":
        raise ValueError("checkpoint must be trained for Town07")
    for key in ("policy_state_dict", "old_policy_state_dict", "arguments"):
        if key not in checkpoint:
            raise ValueError("checkpoint is missing {}".format(key))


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
            client.apply_batch([carla.command.DestroyActor(actor.id) for actor in targets])
            time.sleep(0.2)
        for name in ("sensor_list", "actor_list", "walker_list"):
            values = getattr(env, name, None)
            if hasattr(values, "clear"):
                values.clear()
    except Exception:
        pass


def velocity_kph(vehicle):
    velocity = vehicle.get_velocity()
    return math.sqrt(velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2) * 3.6


def location_dict(vehicle):
    location = vehicle.get_location()
    return {"x": float(location.x), "y": float(location.y), "z": float(location.z)}


def control_dict(control):
    return {
        "steer": float(control.steer),
        "throttle": float(control.throttle),
        "brake": float(control.brake),
    }


class EncoderProbe(object):
    """Capture distribution heads from the normal encoder pass."""

    def __init__(self, encoder):
        self.mu = None
        self.log_sigma = None
        self.handles = [
            encoder.conv_encoder.mu.register_forward_hook(self._capture_mu),
            encoder.conv_encoder.sigma.register_forward_hook(self._capture_log_sigma),
        ]

    def _capture_mu(self, _module, _inputs, output):
        self.mu = output.detach()

    def _capture_log_sigma(self, _module, _inputs, output):
        self.log_sigma = output.detach()

    def values(self):
        if self.mu is None or self.log_sigma is None:
            raise RuntimeError("encoder probe has not observed a forward pass")
        return self.mu, self.log_sigma, torch.exp(self.log_sigma)

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []


def tensor_stats(value):
    value = value.detach().cpu().float().view(-1)
    return {
        "min": float(value.min().item()),
        "max": float(value.max().item()),
        "mean": float(value.mean().item()),
        "std": float(value.std(unbiased=False).item()),
        "rms": float(torch.sqrt(torch.mean(value * value)).item()),
        "finite": bool(torch.isfinite(value).all().item()),
    }


def capture_torch_rng():
    value = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        value["cuda"] = torch.cuda.get_rng_state_all()
    return value


def restore_torch_rng(value):
    torch.set_rng_state(value["cpu"])
    if "cuda" in value:
        torch.cuda.set_rng_state_all(value["cuda"])


def repeated_latent_stats(encoder, observation, repeats):
    state = capture_torch_rng()
    samples = []
    try:
        with torch.no_grad():
            for _ in range(repeats):
                encoded = encoder.process(observation)
                samples.append(encoded[: encoder.latent_dim].detach().cpu().float())
    finally:
        restore_torch_rng(state)
    stacked = torch.stack(samples, dim=0)
    per_dimension_std = stacked.std(dim=0, unbiased=False)
    centered = stacked - stacked.mean(dim=0, keepdim=True)
    return {
        "repeats": repeats,
        "mean_per_dimension_std": float(per_dimension_std.mean().item()),
        "max_per_dimension_std": float(per_dimension_std.max().item()),
        "sample_deviation_rms": float(torch.sqrt(torch.mean(centered * centered)).item()),
        "max_sample_deviation": float(centered.abs().max().item()),
    }


def safe_vehicle_state(vehicle):
    try:
        return {
            "control": control_dict(vehicle.get_control()),
            "velocity_kph": float(velocity_kph(vehicle)),
            "location": location_dict(vehicle),
        }
    except Exception:
        return None


def aggregate(result):
    traces = [record for episode in result["episodes"] for record in episode["trace"]]
    live = [record for record in traces if record["post_return_vehicle"] is not None]
    repeated = [record["vae_repeat"] for record in traces if record["vae_repeat"]]

    def values(path):
        output = []
        for record in live:
            current = record
            for key in path:
                current = current[key]
            output.append(float(current))
        return output

    raw_steer = [float(record["raw_action"]["steer"]) for record in traces]
    applied_steer = values(["post_return_vehicle", "control", "steer"])
    nav_velocity_pre_error = [
        abs(float(record["returned_navigation"]["velocity_kph"]) - float(record["pre_action_vehicle"]["velocity_kph"]))
        for record in live
    ]
    nav_velocity_post_error = [
        abs(float(record["returned_navigation"]["velocity_kph"]) - float(record["post_return_vehicle"]["velocity_kph"]))
        for record in live
    ]
    nav_steer_applied_error = [
        abs(float(record["returned_navigation"]["previous_steer"]) - float(record["post_return_vehicle"]["control"]["steer"]))
        for record in live
    ]
    expected_actual_steer_error = [
        abs(float(record["expected_applied_control"]["steer"]) - float(record["post_return_vehicle"]["control"]["steer"]))
        for record in live
    ]
    expected_actual_throttle_error = [
        abs(float(record["expected_applied_control"]["throttle"]) - float(record["post_return_vehicle"]["control"]["throttle"]))
        for record in live
    ]
    frame_deltas = [int(record["world_frame_after"] - record["world_frame_before"]) for record in traces]
    camera_frame_deltas = [
        int(record["returned_camera_frame"] - record["input_camera_frame"])
        for record in traces
    ]
    camera_queue_depths = [int(record["camera_queue_depth_after_return"]) for record in traces]
    sigma_means = [float(record["vae"]["sigma"]["mean"]) for record in traces]
    sigma_maxes = [float(record["vae"]["sigma"]["max"]) for record in traces]
    progress_rewards = [float(record["reward_components"]["progress_reward"]) for record in traces]
    rewards = [float(record["reward"]) for record in traces]
    return {
        "steps": len(traces),
        "live_post_return_steps": len(live),
        "raw_steer": {
            "mean_abs": float(np.mean(np.abs(raw_steer))),
            "max_abs": float(np.max(np.abs(raw_steer))),
            "std": float(np.std(raw_steer)),
        },
        "applied_steer": {
            "mean_abs": float(np.mean(np.abs(applied_steer))),
            "max_abs": float(np.max(np.abs(applied_steer))),
            "std": float(np.std(applied_steer)),
        } if applied_steer else None,
        "mean_abs_raw_minus_applied_steer": float(np.mean(nav_steer_applied_error)) if nav_steer_applied_error else None,
        "expected_vs_actual_control_mean_abs_error": {
            "steer": float(np.mean(expected_actual_steer_error)),
            "throttle": float(np.mean(expected_actual_throttle_error)),
        } if expected_actual_steer_error else None,
        "returned_nav_velocity_mean_abs_error_vs_pre_action": float(np.mean(nav_velocity_pre_error)) if nav_velocity_pre_error else None,
        "returned_nav_velocity_mean_abs_error_vs_post_return": float(np.mean(nav_velocity_post_error)) if nav_velocity_post_error else None,
        "returned_nav_velocity_matches_pre_action_fraction_1e_4": float(np.mean(np.array(nav_velocity_pre_error) < 1e-4)) if nav_velocity_pre_error else None,
        "world_frame_delta": {
            "min": int(np.min(frame_deltas)),
            "max": int(np.max(frame_deltas)),
            "mean": float(np.mean(frame_deltas)),
        },
        "camera_frame_delta": {
            "min": int(np.min(camera_frame_deltas)),
            "max": int(np.max(camera_frame_deltas)),
            "mean": float(np.mean(camera_frame_deltas)),
            "zero_fraction": float(np.mean(np.array(camera_frame_deltas) == 0)),
            "negative_fraction": float(np.mean(np.array(camera_frame_deltas) < 0)),
        },
        "camera_queue_depth_after_return": {
            "max": int(np.max(camera_queue_depths)),
            "mean": float(np.mean(camera_queue_depths)),
            "nonempty_fraction": float(np.mean(np.array(camera_queue_depths) > 0)),
        },
        "vae_sigma": {
            "mean_of_means": float(np.mean(sigma_means)),
            "max_observed": float(np.max(sigma_maxes)),
        },
        "vae_repeat": {
            "measurements": len(repeated),
            "mean_sample_deviation_rms": float(np.mean([value["sample_deviation_rms"] for value in repeated])),
            "max_sample_deviation": float(np.max([value["max_sample_deviation"] for value in repeated])),
        } if repeated else None,
        "reward": {
            "sum": float(np.sum(rewards)),
            "progress_reward_sum": float(np.sum(progress_rewards)),
            "progress_fraction_of_positive_reward": float(np.sum(progress_rewards) / max(np.sum(np.maximum(rewards, 0.0)), 1e-12)),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--route-file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--episode-length", type=int, default=20000)
    parser.add_argument("--max-simulation-seconds", type=float, default=180.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--latent-repeat-frequency", type=int, default=25)
    parser.add_argument("--latent-repeats", type=int, default=8)
    parser.add_argument("--flush-every", type=int, default=100)
    args = parser.parse_args()
    if args.episodes <= 0 or args.episode_length <= 0:
        raise ValueError("episodes and episode length must be positive")
    if args.max_simulation_seconds <= 0 or args.latent_repeat_frequency <= 0:
        raise ValueError("diagnostic intervals must be positive")
    if args.latent_repeats < 2 or args.flush_every <= 0:
        raise ValueError("latent repeats must be at least two and flush interval positive")

    project_root = os.path.abspath(args.project_root)
    checkpoint_path = os.path.abspath(args.checkpoint)
    route_file = os.path.abspath(args.route_file)
    output = os.path.abspath(args.output)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    validate_checkpoint(checkpoint)
    if checkpoint["route_sha256"] != sha256(route_file):
        raise ValueError("route file differs from the training checkpoint")

    route_laps = int(checkpoint["environment"]["route_laps"])
    training_arguments = checkpoint["arguments"]
    terminal_penalty = float(training_arguments["terminal_penalty"])
    progress_reward_scale = float(training_arguments["progress_reward_scale"])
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
        raise RuntimeError("diagnostic requires paper-protocol asynchronous CARLA")
    env = CarlaEnvironment(
        client,
        world,
        "Town07",
        checkpoint_frequency=None,
        progress_reward_scale=progress_reward_scale,
        terminal_penalty=terminal_penalty,
        max_simulation_seconds=args.max_simulation_seconds,
    )
    encoder = EncodeState(LATENT_DIM)
    encoder_probe = EncoderProbe(encoder)
    agent = PPOAgent("Town07", float(checkpoint["action_std"]))
    agent.old_policy.load_state_dict(checkpoint["old_policy_state_dict"], strict=True)
    agent.policy.load_state_dict(checkpoint["policy_state_dict"], strict=True)
    agent.old_policy.eval()
    agent.policy.eval()

    result = {
        "format": "paper-protocol-town07-trajectory-diagnostic-v1",
        "diagnostic_only": True,
        "training_or_update_performed": False,
        "project_root": project_root,
        "revision": git_revision(project_root),
        "checkpoint": checkpoint_path,
        "checkpoint_sha256": sha256(checkpoint_path),
        "checkpoint_timestep": int(checkpoint["timestep"]),
        "checkpoint_episode": int(checkpoint["episode"]),
        "checkpoint_updates": int(checkpoint["updates"]),
        "actor_action": "mean",
        "vae_latent": "seeded_reparameterized_sample",
        "vae_encoder_sha256": sha256(os.path.join(project_root, "autoencoder", "model", "var_encoder_model.pth")),
        "route_sha256": sha256(route_file),
        "route_laps": route_laps,
        "seed": args.seed,
        "training_progress_reward_scale": progress_reward_scale,
        "training_terminal_penalty": terminal_penalty,
        "max_simulation_seconds": args.max_simulation_seconds,
        "synchronous_mode": bool(world.get_settings().synchronous_mode),
        "episodes": [],
    }
    atomic_json_write(result, output)

    try:
        for episode_index in range(args.episodes):
            env.fresh_start = True
            env.checkpoint_waypoint_index = 0
            env.current_waypoint_index = 0
            raw_observation = env.reset(force_route_start=True)
            if raw_observation is None:
                raise RuntimeError("environment reset returned None")
            with torch.no_grad():
                encoded_observation = encoder.process(raw_observation)
            episode = {"episode": episode_index + 1, "trace": []}
            result["episodes"].append(episode)
            total_reward = 0.0
            done = False
            started = time.time()
            for step_index in range(args.episode_length):
                frame_before = int(world.get_snapshot().frame)
                input_camera_frame = int(env.image_frame)
                camera_queue_depth_before = len(env.camera_obj.front_camera)
                pre_vehicle = safe_vehicle_state(env.vehicle)
                previous_raw_steer = float(env.previous_steer)
                previous_raw_throttle = float(env.throttle)
                navigation_used = [float(value) for value in raw_observation[1]]
                mu, log_sigma, sigma = encoder_probe.values()
                repeat = None
                if step_index % args.latent_repeat_frequency == 0:
                    repeat = repeated_latent_stats(encoder, raw_observation, args.latent_repeats)
                action = agent.get_action(encoded_observation, train=False)
                raw_steer = max(min(float(action[0]), 1.0), -1.0)
                raw_throttle = max(min(float((action[1] + 1.0) / 2.0), 1.0), 0.0)
                expected_applied = {
                    "steer": 0.9 * previous_raw_steer + 0.1 * raw_steer,
                    "throttle": 0.9 * previous_raw_throttle + 0.1 * raw_throttle,
                }
                waypoint_before = int(env.current_waypoint_index)
                transition = env.step(action)
                if transition is None:
                    raise RuntimeError("environment step failed without a transition")
                next_observation, reward, done, info = transition
                frame_after = int(world.get_snapshot().frame)
                returned_camera_frame = int(env.image_frame)
                camera_queue_depth_after = (
                    len(env.camera_obj.front_camera)
                    if env.camera_obj is not None
                    else 0
                )
                post_vehicle = safe_vehicle_state(env.vehicle)
                waypoint_after = int(env.current_waypoint_index)
                waypoint_progress = max(0, waypoint_after - waypoint_before)
                returned_nav = [float(value) for value in next_observation[1]]
                record = {
                    "step": step_index + 1,
                    "world_frame_before": frame_before,
                    "world_frame_after": frame_after,
                    "input_camera_frame": input_camera_frame,
                    "returned_camera_frame": returned_camera_frame,
                    "camera_queue_depth_before_action": camera_queue_depth_before,
                    "camera_queue_depth_after_return": camera_queue_depth_after,
                    "pre_action_vehicle": pre_vehicle,
                    "post_return_vehicle": post_vehicle,
                    "navigation_used": {
                        "throttle": navigation_used[0],
                        "velocity_kph": navigation_used[1],
                        "previous_steer": navigation_used[2],
                        "normalized_distance": navigation_used[3],
                        "signed_normalized_angle": navigation_used[4],
                    },
                    "returned_navigation": {
                        "throttle": returned_nav[0],
                        "velocity_kph": returned_nav[1],
                        "previous_steer": returned_nav[2],
                        "normalized_distance": returned_nav[3],
                        "signed_normalized_angle": returned_nav[4],
                    },
                    "raw_action": {"steer": raw_steer, "throttle": raw_throttle},
                    "previous_raw_action": {
                        "steer": previous_raw_steer,
                        "throttle": previous_raw_throttle,
                    },
                    "expected_applied_control": expected_applied,
                    "waypoint_before": waypoint_before,
                    "waypoint_after": waypoint_after,
                    "reward": float(reward),
                    "reward_components": {
                        "progress_reward": float(progress_reward_scale * waypoint_progress),
                        "non_progress_or_terminal_reward": float(reward - progress_reward_scale * waypoint_progress),
                    },
                    "done": bool(done),
                    "termination_reason": getattr(env, "termination_reason", None),
                    "vae": {
                        "mu": tensor_stats(mu),
                        "log_sigma": tensor_stats(log_sigma),
                        "sigma": tensor_stats(sigma),
                        "sampled_latent": tensor_stats(encoded_observation[:LATENT_DIM]),
                    },
                    "vae_repeat": repeat,
                }
                episode["trace"].append(record)
                total_reward += float(reward)
                if (step_index + 1) % args.flush_every == 0:
                    atomic_json_write(result, output)
                    print(
                        "DIAGNOSTIC_PROGRESS episode={} step={} waypoint={} reward={:.3f}".format(
                            episode_index + 1, step_index + 1, waypoint_after, total_reward
                        ),
                        flush=True,
                    )
                if done:
                    break
                raw_observation = next_observation
                with torch.no_grad():
                    encoded_observation = encoder.process(raw_observation)

            route_target = env.route_laps * len(env.route_waypoints) - 2
            episode["summary"] = {
                "steps": len(episode["trace"]),
                "reward": total_reward,
                "termination_reason": getattr(env, "termination_reason", None) if done else "episode_step_safety_limit",
                "current_waypoint_index": int(env.current_waypoint_index),
                "route_target_index": int(route_target),
                "route_completion": min(max(int(env.current_waypoint_index) / float(route_target), 0.0), 1.0),
                "wall_seconds": time.time() - started,
            }
            atomic_json_write(result, output)
            print(
                "DIAGNOSTIC_EPISODE episode={} steps={} waypoint={} completion={:.5f} reason={}".format(
                    episode_index + 1,
                    episode["summary"]["steps"],
                    episode["summary"]["current_waypoint_index"],
                    episode["summary"]["route_completion"],
                    episode["summary"]["termination_reason"],
                ),
                flush=True,
            )
    finally:
        encoder_probe.close()
        cleanup_environment(env)

    result["summary"] = aggregate(result)
    atomic_json_write(result, output)
    print("PAPER_TOWN07_DIAGNOSTIC_COMPLETE {}".format(output), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
