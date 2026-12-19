#!/usr/bin/env python3
"""Faithful Town07 PPO training wrapper around the author's implementation.

The wrapper isolates outputs and adds restart-safe checkpoints/metrics. It does not
change the PPO return, advantage, clipping, loss, batching, or optimizer code.
"""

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


FORMAT = "paper-author-source-ppo-v1"
PAPER_PARAMETERS = {
    "town": "Town07",
    "seed": 0,
    "total_timesteps": 2000000,
    "episode_length": 7500,
    "episodes_per_update": 10,
    "ppo_epochs": 7,
    "learning_rate": 1e-4,
    "gamma": 0.99,
    "clip": 0.2,
    "value_loss_scale": 0.5,
    "entropy_loss_scale": 0.01,
    "action_std_initial": 0.2,
    "action_std_after_switch": 0.1,
    "action_std_switch_timestep": 1000000,
    "checkpoint_frequency_m": 100,
    "terminal_penalty": 10.0,
    "dynamic_vehicles": 0,
    "pedestrians": 0,
}
CAMERA_CONTRACT = "carla-bgra-to-rgb-hwc-uint8_then-float32-chw-div255"
STATE_CONTRACT = (
    "vae-z95+throttle+speed_over_target+previous_steer+"
    "signed_distance_over_3m+signed_heading_over_20deg"
)
TEMPORAL_CONTRACT = "author-asynchronous-environment"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(4 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def atomic_json(value, path):
    temporary = path + ".tmp"
    with open(temporary, "w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def atomic_torch(value, path):
    temporary = path + ".tmp"
    torch.save(value, temporary)
    os.replace(temporary, path)


def git_revision(project_root):
    return subprocess.check_output(
        ["git", "-C", project_root, "rev-parse", "HEAD"],
        universal_newlines=True,
    ).strip()


def rng_state():
    result = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        result["torch_cuda"] = torch.cuda.get_rng_state_all()
    return result


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def route_state(env):
    return [
        {
            "road_id": int(waypoint.road_id),
            "section_id": int(waypoint.section_id),
            "lane_id": int(waypoint.lane_id),
            "s": float(waypoint.s),
            "x": float(waypoint.transform.location.x),
            "y": float(waypoint.transform.location.y),
            "z": float(waypoint.transform.location.z),
        }
        for waypoint in (env.route_waypoints or [])
    ]


def restore_route(env, records, carla):
    route = []
    for record in records:
        waypoint = env.map.get_waypoint_xodr(
            int(record["road_id"]), int(record["lane_id"]), float(record["s"])
        )
        if waypoint is None:
            raise RuntimeError("checkpoint route waypoint is missing")
        actual = (
            int(waypoint.road_id), int(waypoint.section_id), int(waypoint.lane_id)
        )
        expected = (
            int(record["road_id"]), int(record["section_id"]), int(record["lane_id"])
        )
        error = waypoint.transform.location.distance(
            carla.Location(
                x=float(record["x"]), y=float(record["y"]), z=float(record["z"])
            )
        )
        if actual != expected or error > 0.25:
            raise RuntimeError(
                "checkpoint route mismatch expected={} actual={} error={}".format(
                    expected, actual, error
                )
            )
        route.append(waypoint)
    if len(route) != 751:
        raise RuntimeError("Town07 author route must contain 751 waypoints")
    env.route_waypoints = route
    env.total_distance = 750


def memory_sizes(memory):
    return {
        "observation": len(memory.observation),
        "actions": len(memory.actions),
        "log_probs": len(memory.log_probs),
        "rewards": len(memory.rewards),
        "dones": len(memory.dones),
    }


def all_parameters_finite(agent):
    return all(
        torch.isfinite(parameter).all().item()
        for network in (agent.policy, agent.old_policy)
        for parameter in network.parameters()
    )


def infer_reason(env):
    explicit = getattr(env, "termination_reason", None)
    if explicit:
        return explicit
    if env.current_waypoint_index >= len(env.route_waypoints) - 2:
        return "route_complete"
    if env.collision_history:
        return "collision"
    if env.distance_from_center > env.max_distance_from_center:
        return "offroad"
    if env.velocity > env.max_speed:
        return "overspeed"
    if env.episode_start_time + 10 < time.time() and env.velocity < 1.0:
        return "stall"
    if env.timesteps >= PAPER_PARAMETERS["episode_length"]:
        return "episode_limit"
    return "terminal"


def cleanup(env, carla):
    target_ids = set()
    for name in ("sensor_list", "actor_list", "walker_list"):
        for value in list(getattr(env, name, [])):
            actor_id = getattr(value, "id", value)
            if actor_id is not None:
                target_ids.add(int(actor_id))
    if target_ids:
        env.client.apply_batch(
            [carla.command.DestroyActor(actor_id) for actor_id in sorted(target_ids)]
        )


def checkpoint(agent, env, counters, action_std, metrics, manifest_hash):
    sizes = memory_sizes(agent.memory)
    if any(sizes.values()):
        raise RuntimeError("checkpoint boundary has non-empty PPO buffer: {}".format(sizes))
    if not all_parameters_finite(agent):
        raise RuntimeError("non-finite PPO parameter at checkpoint boundary")
    return {
        "format": FORMAT,
        "manifest_sha256": manifest_hash,
        "policy_state_dict": agent.policy.state_dict(),
        "old_policy_state_dict": agent.old_policy.state_dict(),
        "optimizer_state_dict": agent.optimizer.state_dict(),
        "timestep": int(counters["timestep"]),
        "episode": int(counters["episode"]),
        "updates": int(counters["updates"]),
        "action_std": float(action_std),
        "rng": rng_state(),
        "buffer_sizes": sizes,
        "environment": {
            "checkpoint_waypoint_index": int(env.checkpoint_waypoint_index),
            "checkpoint_frequency": env.checkpoint_frequency,
            "fresh_start": bool(env.fresh_start),
            "current_waypoint_index": int(env.current_waypoint_index),
            "route": route_state(env),
        },
        "episode_metrics": list(metrics),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--total-timesteps", type=int, default=2000000)
    parser.add_argument("--resume")
    args = parser.parse_args()

    if args.total_timesteps <= 0:
        raise ValueError("total timesteps must be positive")
    project_root = os.path.abspath(args.project_root)
    output_dir = os.path.abspath(args.output_dir)
    if args.resume:
        if not os.path.isdir(output_dir):
            raise ValueError("resume output directory does not exist")
    else:
        os.makedirs(output_dir, exist_ok=False)
    os.environ["CARLA_NUMBER_OF_VEHICLES"] = "0"
    os.environ["CARLA_NUMBER_OF_PEDESTRIANS"] = "0"
    os.environ["CARLA_VISUAL_DISPLAY"] = "0"
    os.chdir(project_root)
    sys.path.insert(0, project_root)

    from encoder_init import EncodeState
    from networks.on_policy.ppo.agent import PPOAgent
    from parameters import LATENT_DIM, PPO_LEARNING_RATE
    from simulation.connection import ClientConnection, carla
    from simulation.environment import CarlaEnvironment

    if float(PPO_LEARNING_RATE) != PAPER_PARAMETERS["learning_rate"]:
        raise RuntimeError("author PPO learning rate no longer matches the paper")

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    client, world = ClientConnection("Town07").setup()
    env = CarlaEnvironment(client, world, "Town07", checkpoint_frequency=100)
    encoder = EncodeState(LATENT_DIM)
    agent = PPOAgent("Town07", 0.2)
    counters = {"timestep": 0, "episode": 0, "updates": 0}
    action_std = 0.2
    metrics = []

    vae_path = os.path.join(project_root, "autoencoder", "model", "var_encoder_model.pth")
    manifest = {
        "format": FORMAT,
        "revision": git_revision(project_root),
        "camera_contract": CAMERA_CONTRACT,
        "state_contract": STATE_CONTRACT,
        "temporal_contract": TEMPORAL_CONTRACT,
        "paper_parameters": dict(PAPER_PARAMETERS),
        "requested_total_timesteps": int(args.total_timesteps),
        "vae_path": vae_path,
        "vae_sha256": sha256(vae_path),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "carla_client": client.get_client_version(),
        "carla_server": client.get_server_version(),
        "synchronous_mode": bool(world.get_settings().synchronous_mode),
        "resume": os.path.abspath(args.resume) if args.resume else None,
    }
    manifest_path = os.path.join(output_dir, "run_manifest.json")
    atomic_json(manifest, manifest_path)
    manifest_hash = sha256(manifest_path)

    if args.resume:
        saved = torch.load(args.resume, map_location="cpu")
        if saved.get("format") != FORMAT:
            raise ValueError("resume checkpoint format mismatch")
        prior_manifest = saved.get("manifest_sha256")
        # The resume field changes by design, so validate semantic contracts directly.
        if manifest["camera_contract"] != CAMERA_CONTRACT or manifest["state_contract"] != STATE_CONTRACT:
            raise ValueError("resume observation contract mismatch")
        agent.policy.load_state_dict(saved["policy_state_dict"], strict=True)
        agent.old_policy.load_state_dict(saved["old_policy_state_dict"], strict=True)
        agent.optimizer.load_state_dict(saved["optimizer_state_dict"])
        counters = {
            "timestep": int(saved["timestep"]),
            "episode": int(saved["episode"]),
            "updates": int(saved["updates"]),
        }
        action_std = float(saved["action_std"])
        agent.set_action_std(action_std)
        metrics = list(saved["episode_metrics"])
        restore_route(env, saved["environment"]["route"], carla)
        env.checkpoint_waypoint_index = int(
            saved["environment"]["checkpoint_waypoint_index"]
        )
        env.checkpoint_frequency = saved["environment"]["checkpoint_frequency"]
        env.fresh_start = bool(saved["environment"]["fresh_start"])
        env.current_waypoint_index = int(saved["environment"]["current_waypoint_index"])
        restore_rng(saved["rng"])
        print("STRICT_RESUME prior_manifest_sha256={}".format(prior_manifest), flush=True)

    metrics_path = os.path.join(output_dir, "episode_metrics.json")
    latest_path = os.path.join(output_dir, "latest.pt")
    try:
        while True:
            start_waypoint = int(env.checkpoint_waypoint_index if not env.fresh_start else 0)
            observation = env.reset()
            if observation is None:
                raise RuntimeError("author environment reset returned None")
            observation = encoder.process(observation)
            reward_sum = 0.0
            started = time.time()
            done = False
            for step in range(PAPER_PARAMETERS["episode_length"]):
                action = agent.get_action(observation, train=True)
                transition = env.step(action)
                if transition is None:
                    raise RuntimeError("author environment step returned None")
                next_observation, reward, done, info = transition
                agent.memory.rewards.append(reward)
                agent.memory.dones.append(done)
                counters["timestep"] += 1
                reward_sum += float(reward)
                if (
                    counters["timestep"] >= PAPER_PARAMETERS["action_std_switch_timestep"]
                    and action_std != PAPER_PARAMETERS["action_std_after_switch"]
                ):
                    action_std = PAPER_PARAMETERS["action_std_after_switch"]
                    agent.set_action_std(action_std)
                    print("PAPER_ACTION_STD_SWITCH timestep={} action_std={}".format(counters["timestep"], action_std), flush=True)
                if done:
                    break
                observation = encoder.process(next_observation)
            if not done:
                raise RuntimeError("author environment did not terminate at episode limit")

            counters["episode"] += 1
            target = len(env.route_waypoints) - 2
            current = int(env.current_waypoint_index)
            record = {
                "episode": counters["episode"],
                "timestep": counters["timestep"],
                "steps": step + 1,
                "reward": reward_sum,
                "episode_start_waypoint_index": start_waypoint,
                "current_waypoint_index": current,
                "delta_waypoint": current - start_waypoint,
                "route_completion": min(max(current / float(target), 0.0), 1.0),
                "termination_reason": infer_reason(env),
                "action_std": action_std,
                "wall_seconds": time.time() - started,
                "distance_covered_source_metric": float(info[0]),
                "center_lane_deviation": float(info[1]),
                "checkpoint_frequency": env.checkpoint_frequency,
            }
            metrics.append(record)
            atomic_json(metrics, metrics_path)
            print(
                "STRICT_PAPER_EPISODE episode={} timestep={} start={} waypoint={} delta={} reward={:.3f} steps={} reason={}".format(
                    record["episode"], record["timestep"], start_waypoint, current,
                    record["delta_waypoint"], reward_sum, record["steps"],
                    record["termination_reason"],
                ), flush=True,
            )

            if counters["episode"] % PAPER_PARAMETERS["episodes_per_update"] == 0:
                agent.learn()
                counters["updates"] += 1
                saved = checkpoint(
                    agent, env, counters, action_std, metrics, manifest_hash
                )
                atomic_torch(saved, latest_path)
                if counters["updates"] == 1 or counters["timestep"] // 100000 > (counters["timestep"] - record["steps"]) // 100000:
                    atomic_torch(
                        saved,
                        os.path.join(
                            output_dir,
                            "milestone-steps-{:07d}.pt".format(
                                (counters["timestep"] // 100000) * 100000
                            ),
                        ),
                    )
                print(
                    "STRICT_PPO_UPDATE update={} episode={} timestep={} buffer_empty=1 finite=1 checkpoint={}".format(
                        counters["updates"], counters["episode"], counters["timestep"], latest_path
                    ), flush=True,
                )
                if counters["timestep"] >= args.total_timesteps:
                    break
    finally:
        cleanup(env, carla)

    print(
        "STRICT_PAPER_TARGET_REACHED episode={} timestep={} updates={}".format(
            counters["episode"], counters["timestep"], counters["updates"]
        ), flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
