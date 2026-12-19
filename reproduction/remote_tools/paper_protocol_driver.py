#!/usr/bin/env python3
"""Paper-protocol PPO trainer with update-boundary strong checkpoints."""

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


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(4 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def atomic_torch_save(value, path):
    temporary = path + ".tmp"
    torch.save(value, temporary)
    os.replace(temporary, path)


def atomic_json_write(value, path):
    temporary = path + ".tmp"
    with open(temporary, "w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def capture_rng():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def git_revision(project_root):
    try:
        return subprocess.check_output(
            ["git", "-C", project_root, "rev-parse", "HEAD"],
            universal_newlines=True,
            stderr=subprocess.STDOUT,
        ).strip()
    except Exception:
        return None


def cleanup_environment(env):
    for collection in ("sensor_list", "actor_list"):
        for actor in list(getattr(env, collection, [])):
            try:
                actor.destroy()
            except Exception:
                pass
    walker_ids = list(getattr(env, "walker_list", []))
    if walker_ids:
        try:
            for actor in env.world.get_actors(walker_ids):
                try:
                    actor.destroy()
                except Exception:
                    pass
        except Exception:
            pass


def environment_state(env):
    return {
        "checkpoint_waypoint_index": int(env.checkpoint_waypoint_index),
        "checkpoint_frequency": env.checkpoint_frequency,
        "fresh_start": bool(env.fresh_start),
        "current_waypoint_index": int(env.current_waypoint_index),
        "route_laps": int(env.route_laps),
        "town": env.town,
    }


def restore_environment_state(env, state):
    if state["town"] != env.town:
        raise ValueError("checkpoint town does not match requested town")
    if int(state["route_laps"]) != int(env.route_laps):
        raise ValueError("checkpoint route lap count does not match")
    env.route_waypoints = env._load_paper_route()
    env.total_distance = len(env.route_waypoints) - 1
    env.checkpoint_waypoint_index = int(state["checkpoint_waypoint_index"])
    env.checkpoint_frequency = state["checkpoint_frequency"]
    env.fresh_start = bool(state["fresh_start"])
    env.current_waypoint_index = int(state["current_waypoint_index"])


def buffer_state(memory):
    return {
        "observation": list(memory.observation),
        "actions": list(memory.actions),
        "log_probs": list(memory.log_probs),
        "rewards": list(memory.rewards),
        "dones": list(memory.dones),
    }


def assert_empty_buffer(memory):
    sizes = {
        "observation": len(memory.observation),
        "actions": len(memory.actions),
        "log_probs": len(memory.log_probs),
        "rewards": len(memory.rewards),
        "dones": len(memory.dones),
    }
    if any(sizes.values()):
        raise RuntimeError("strong checkpoint requested with non-empty buffer: {}".format(sizes))


def checkpoint_value(
    agent,
    env,
    timestep,
    episode,
    updates,
    action_std,
    scores,
    episode_metrics,
    args,
    route_hash,
    last_milestone_bucket,
):
    assert_empty_buffer(agent.memory)
    return {
        "format": "paper-protocol-ppo-v1",
        "policy_state_dict": agent.policy.state_dict(),
        "old_policy_state_dict": agent.old_policy.state_dict(),
        "optimizer_state_dict": agent.optimizer.state_dict(),
        "timestep": int(timestep),
        "episode": int(episode),
        "updates": int(updates),
        "action_std": float(action_std),
        "rng": capture_rng(),
        "buffer": buffer_state(agent.memory),
        "environment": environment_state(env),
        "scores": list(scores),
        "episode_metrics": list(episode_metrics),
        "arguments": vars(args),
        "route_sha256": route_hash,
        "last_milestone_bucket": int(last_milestone_bucket),
    }


def infer_reason(env, reward, route_target):
    if env.current_waypoint_index >= route_target:
        return "route_complete"
    if len(env.collision_history) != 0:
        return "collision"
    if env.distance_from_center > env.max_distance_from_center:
        return "offroad"
    if env.velocity > env.max_speed:
        return "overspeed"
    if env.timesteps >= 7500:
        return "timeout"
    if reward <= -10 and env.velocity < 1.0:
        return "stall"
    return "unknown"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--town", required=True, choices=["Town02", "Town07"])
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--route-file", required=True)
    parser.add_argument("--total-timesteps", type=int, required=True)
    parser.add_argument("--resume")
    parser.add_argument("--initial-policy")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episode-length", type=int, default=7500)
    parser.add_argument("--episodes-per-update", type=int, default=10)
    parser.add_argument("--action-std-initial", type=float, default=0.2)
    parser.add_argument("--action-std-after-switch", type=float, default=0.1)
    parser.add_argument("--action-std-switch-timestep", type=int, default=1000000)
    parser.add_argument("--route-laps", type=int, default=3)
    args = parser.parse_args()

    if args.episodes_per_update != 10:
        raise ValueError("paper main protocol requires 10 complete episodes per update")
    project_root = os.path.abspath(args.project_root)
    output_dir = os.path.abspath(args.output_dir)
    route_file = os.path.abspath(args.route_file)
    os.makedirs(output_dir, exist_ok=True)
    os.environ["CARLA_PAPER_PROTOCOL"] = "1"
    os.environ["CARLA_NUMBER_OF_PEDESTRIANS"] = "0"
    os.environ["CARLA_VISUAL_DISPLAY"] = "0"
    os.environ["CARLA_ROUTE_LAPS"] = str(args.route_laps)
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

    client, world = ClientConnection(args.town).setup()
    env = CarlaEnvironment(client, world, args.town)
    encoder = EncodeState(LATENT_DIM)
    agent = PPOAgent(args.town, args.action_std_initial)
    timestep = 0
    episode = 0
    updates = 0
    action_std = args.action_std_initial
    scores = []
    episode_metrics = []
    route_hash = sha256(route_file)
    last_milestone_bucket = 0

    if args.initial_policy and args.resume:
        raise ValueError("use either --initial-policy or --resume, not both")
    if args.initial_policy:
        initial = torch.load(args.initial_policy, map_location="cpu")
        agent.policy.load_state_dict(initial, strict=True)
        agent.old_policy.load_state_dict(initial, strict=True)
    if args.resume:
        resume = torch.load(args.resume, map_location="cpu")
        if resume.get("format") != "paper-protocol-ppo-v1":
            raise ValueError("unsupported checkpoint format")
        if resume["route_sha256"] != route_hash:
            raise ValueError("route hash differs from checkpoint")
        agent.policy.load_state_dict(resume["policy_state_dict"], strict=True)
        agent.old_policy.load_state_dict(resume["old_policy_state_dict"], strict=True)
        agent.optimizer.load_state_dict(resume["optimizer_state_dict"])
        timestep = int(resume["timestep"])
        episode = int(resume["episode"])
        updates = int(resume["updates"])
        action_std = float(resume["action_std"])
        scores = list(resume["scores"])
        episode_metrics = list(resume["episode_metrics"])
        last_milestone_bucket = int(resume.get("last_milestone_bucket", 0))
        if any(len(resume["buffer"][name]) for name in resume["buffer"]):
            raise ValueError("only empty-buffer update-boundary checkpoints are accepted")
        agent.set_action_std(action_std)
        restore_environment_state(env, resume["environment"])
        restore_rng(resume["rng"])

    manifest = {
        "format": "paper-protocol-ppo-run-v1",
        "project_root": project_root,
        "revision": git_revision(project_root),
        "town": args.town,
        "route_file": route_file,
        "route_sha256": route_hash,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "client_version": client.get_client_version(),
        "server_version": client.get_server_version(),
        "synchronous_mode": bool(world.get_settings().synchronous_mode),
        "arguments": vars(args),
    }
    atomic_json_write(manifest, os.path.join(output_dir, "run_manifest.json"))
    metrics_path = os.path.join(output_dir, "episode_metrics.json")
    latest_path = os.path.join(output_dir, "latest.pt")
    best_path = os.path.join(output_dir, "best.pt")
    best_mean_reward = max(
        [record.get("mean_reward_last_5", float("-inf")) for record in episode_metrics]
        or [float("-inf")]
    )

    try:
        while True:
            observation = env.reset()
            if observation is None:
                raise RuntimeError("environment reset returned None")
            observation = encoder.process(observation)
            current_reward = 0.0
            started = time.time()
            done = False
            info = [0.0, 0.0]
            last_reward = 0.0
            steps = 0
            for _ in range(args.episode_length):
                action = agent.get_action(observation, train=True)
                transition = env.step(action)
                if transition is None:
                    raise RuntimeError("environment step failed without a transition")
                next_observation, reward, done, info = transition
                if next_observation is None:
                    raise RuntimeError("environment returned an empty observation")
                agent.memory.rewards.append(reward)
                agent.memory.dones.append(done)
                timestep += 1
                steps += 1
                last_reward = float(reward)
                current_reward += last_reward
                if (
                    timestep >= args.action_std_switch_timestep
                    and action_std != args.action_std_after_switch
                ):
                    action_std = args.action_std_after_switch
                    agent.set_action_std(action_std)
                if done:
                    break
                observation = encoder.process(next_observation)

            episode += 1
            scores.append(current_reward)
            route_size = len(env.route_waypoints)
            route_target = env.route_laps * route_size - 2
            current_index = int(env.current_waypoint_index)
            wall_seconds = time.time() - started
            record = {
                "episode": episode,
                "timestep": timestep,
                "steps": steps,
                "reward": current_reward,
                "mean_reward_last_5": float(np.mean(scores[-5:])),
                "route_completion": min(
                    max(current_index / float(route_target), 0.0), 1.0
                ),
                "current_waypoint_index": current_index,
                "route_target_index": route_target,
                "center_lane_deviation": float(info[1]),
                "distance_covered_source_metric": float(info[0]),
                "termination_reason": (
                    infer_reason(env, last_reward, route_target)
                    if done
                    else "episode_length_limit"
                ),
                "wall_seconds": wall_seconds,
                "control_frequency_hz": steps / wall_seconds if wall_seconds else 0.0,
                "action_std": action_std,
            }
            episode_metrics.append(record)
            atomic_json_write(episode_metrics, metrics_path)
            print(
                "TRAIN_EPISODE town={} episode={} timestep={} reward={:.3f} "
                "completion={:.4f} reason={}".format(
                    args.town,
                    episode,
                    timestep,
                    current_reward,
                    record["route_completion"],
                    record["termination_reason"],
                ),
                flush=True,
            )

            if episode % args.episodes_per_update == 0:
                agent.learn()
                updates += 1
                milestone_bucket = timestep // 100000
                write_milestone = (
                    updates == 1 or milestone_bucket > last_milestone_bucket
                )
                if write_milestone:
                    last_milestone_bucket = milestone_bucket
                checkpoint = checkpoint_value(
                    agent,
                    env,
                    timestep,
                    episode,
                    updates,
                    action_std,
                    scores,
                    episode_metrics,
                    args,
                    route_hash,
                    last_milestone_bucket,
                )
                atomic_torch_save(checkpoint, latest_path)
                if write_milestone:
                    milestone = os.path.join(
                        output_dir,
                        "milestone-steps-{:07d}.pt".format(
                            last_milestone_bucket * 100000
                        ),
                    )
                    atomic_torch_save(checkpoint, milestone)
                if record["mean_reward_last_5"] > best_mean_reward:
                    best_mean_reward = record["mean_reward_last_5"]
                    atomic_torch_save(checkpoint, best_path)
                print(
                    "PPO_UPDATE_COMPLETE update={} episode={} timestep={} checkpoint={}".format(
                        updates, episode, timestep, latest_path
                    ),
                    flush=True,
                )
                if timestep >= args.total_timesteps:
                    break
    finally:
        cleanup_environment(env)

    print(
        "PAPER_PROTOCOL_TRAINING_TARGET_REACHED timestep={} episode={} updates={}".format(
            timestep, episode, updates
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
