#!/usr/bin/env python3
"""Collect CARLA BehaviorAgent-guided, 100D VAE-PPO demonstrations.

These are simulated-expert actions executed through CarlaEnvironment.step,
not human driving or unmodified BehaviorAgent VehicleControl rollouts.
"""

import argparse
import gc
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
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(value, path):
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--route-file", required=True)
    parser.add_argument("--carla-pythonapi", required=True)
    parser.add_argument("--starts", type=int, nargs="+", default=[0, 200, 400, 600, 800, 1000])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=2000)
    parser.add_argument("--behavior", choices=["cautious", "normal", "aggressive"], default="aggressive")
    parser.add_argument("--speed-cap-ms", type=float, default=12.0)
    args = parser.parse_args()
    if args.repeats < 2 or args.max_steps < 100 or args.speed_cap_ms <= 0:
        raise ValueError("require at least two repeats and 100 steps")

    project_root = os.path.abspath(args.project_root)
    output_dir = os.path.abspath(args.output_dir)
    route_file = os.path.abspath(args.route_file)
    vae_path = os.path.join(project_root, "autoencoder", "model", "var_encoder_model.pth")
    if not os.path.isfile(vae_path):
        raise FileNotFoundError(vae_path)
    os.chdir(project_root)
    sys.path[:0] = [project_root, os.path.abspath(args.carla_pythonapi)]
    os.environ.update(
        CARLA_PAPER_PROTOCOL="1", CARLA_NUMBER_OF_VEHICLES="0",
        CARLA_NUMBER_OF_PEDESTRIANS="0", CARLA_VISUAL_DISPLAY="0",
        CARLA_ROUTE_LAPS="3", CARLA_ROUTE_FILE=route_file,
    )
    from agents.navigation.behavior_agent import BehaviorAgent
    from agents.navigation.local_planner import RoadOption
    from encoder_init import EncodeState
    from parameters import LATENT_DIM
    from simulation.connection import ClientConnection
    from simulation.environment import CarlaEnvironment
    from train_a0_modern import cleanup_environment

    os.makedirs(output_dir, exist_ok=True)
    if os.path.exists(os.path.join(output_dir, "manifest.json")):
        raise FileExistsError("collection manifest already exists")
    client, world = ClientConnection("Town07").setup()
    encoder = EncodeState(LATENT_DIM)
    manifest = {
        "format": "carla-behavioragent-guided-expert-v1",
        "source": "CARLA BehaviorAgent through CarlaEnvironment.step; not human data",
        "town": world.get_map().name, "carla_server_version": client.get_server_version(),
        "route_sha256": sha256(route_file), "vae_sha256": sha256(vae_path),
        "collector_sha256": sha256(os.path.abspath(__file__)),
        "observation_contract": "frozen VAE mean 95D + navigation 5D = 100D",
        "action_contract": "expert steer; throttle capped at 0.45 and zero above speed cap; expert brake recorded but not directly applied",
        "behavior": args.behavior, "starts": args.starts,
        "repeats": args.repeats, "max_steps": args.max_steps,
        "speed_cap_ms": args.speed_cap_ms, "seed": args.seed, "episodes": [],
    }
    for repeat in range(args.repeats):
        for start in args.starts:
            episode_number = repeat * len(args.starts) + args.starts.index(start) + 1
            seed = args.seed + episode_number - 1
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            env = CarlaEnvironment(
                client, world, "Town07", checkpoint_frequency=None,
                progress_reward_scale=5.0, terminal_penalty=10.0,
                max_simulation_seconds=900.0,
            )
            rows = {name: [] for name in (
                "observations", "actions", "rgb", "navigation", "frame_before",
                "frame_after", "expert_brake", "expert_throttle", "rewards",
            )}
            reason = "step_cap"
            started = time.time()
            try:
                if start:
                    env.checkpoint_waypoint_index = start
                    env.fresh_start = False
                observation = env.reset(force_route_start=(start == 0))
                if observation is None or not 0 <= start < len(env.route_waypoints):
                    raise RuntimeError("invalid expert episode reset")
                expert = BehaviorAgent(env.vehicle, behavior=args.behavior, map_inst=world.get_map())
                route = env.route_waypoints[start:] + env.route_waypoints[:start]
                expert.set_global_plan(
                    [(wp, RoadOption.LANEFOLLOW) for wp in route],
                    stop_waypoint_creation=True,
                )
                for _ in range(args.max_steps):
                    encoded = encoder.process(observation).detach().cpu().numpy().astype(np.float32)
                    if encoded.shape != (100,) or not np.isfinite(encoded).all():
                        raise ValueError("invalid 100D expert observation")
                    control = expert.run_step()
                    governed_throttle = min(max(float(control.throttle), 0.0), 0.45)
                    if env.velocity >= args.speed_cap_ms or control.brake > 0.05:
                        governed_throttle = 0.0
                    action = np.array([
                        np.clip(control.steer, -1.0, 1.0),
                        2.0 * governed_throttle - 1.0,
                    ], dtype=np.float32)
                    before = env.image_frame
                    transition = env.step(action)
                    if transition is None:
                        reason = "environment_transition_failure"
                        break
                    next_observation, reward, done, _ = transition
                    if next_observation is None or env.image_frame is None or env.image_frame <= before:
                        reason = "invalid_post_action_frame"
                        break
                    rows["observations"].append(encoded)
                    rows["actions"].append(action)
                    rows["rgb"].append(np.asarray(observation[0], dtype=np.uint8).copy())
                    rows["navigation"].append(np.asarray(observation[1], dtype=np.float32).copy())
                    rows["frame_before"].append(int(before))
                    rows["frame_after"].append(int(env.image_frame))
                    rows["expert_brake"].append(float(control.brake))
                    rows["expert_throttle"].append(float(control.throttle))
                    rows["rewards"].append(float(reward))
                    if done:
                        reason = env.termination_reason or "terminal_unknown"
                        break
                    observation = next_observation
                if not rows["actions"]:
                    raise RuntimeError("no valid CARLA expert transitions")
                name = "expert_r{:02d}_start{:04d}_seed{:04d}.npz".format(repeat, start, seed)
                path = os.path.join(output_dir, name)
                if os.path.exists(path):
                    raise FileExistsError(path)
                temporary = path + ".tmp.npz"
                np.savez_compressed(temporary, **{
                    key: np.asarray(values) for key, values in rows.items()
                })
                os.replace(temporary, path)
                record = {
                    "episode": episode_number, "repeat": repeat,
                    "split": "validation" if repeat == args.repeats - 1 else "train",
                    "start_waypoint": start, "seed": seed,
                    "valid_steps": len(rows["actions"]),
                    "current_waypoint": int(env.current_waypoint_index),
                    "termination_reason": reason,
                    "brake_steps": int(np.count_nonzero(np.asarray(rows["expert_brake"]) > 0.05)),
                    "wall_seconds": time.time() - started,
                    "file": name, "sha256": sha256(path),
                }
                manifest["episodes"].append(record)
                write_json(manifest, os.path.join(output_dir, "manifest.json"))
                print(
                    "EXPERT_EPISODE {}/{} start={} steps={} wp={} reason={} brake_steps={}".format(
                        episode_number, args.repeats * len(args.starts), start,
                        record["valid_steps"], record["current_waypoint"],
                        reason, record["brake_steps"],
                    ), flush=True,
                )
                if reason not in ("step_cap", "route_complete") or record["valid_steps"] < 300:
                    raise RuntimeError(
                        "expert quality gate failed at episode {}: steps={} reason={}".format(
                            episode_number, record["valid_steps"], reason
                        )
                    )
            finally:
                cleanup_environment(env)
                del env
                gc.collect()
    print("EXPERT_COLLECTION_COMPLETE episodes={} samples={}".format(
        len(manifest["episodes"]), sum(x["valid_steps"] for x in manifest["episodes"])
    ), flush=True)


if __name__ == "__main__":
    main()
