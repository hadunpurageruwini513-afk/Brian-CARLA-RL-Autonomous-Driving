#!/usr/bin/env python3
"""Real-CARLA, no-training smoke for v4 temporal transition semantics."""

import argparse
import json
import math
import os
import sys
import time

import numpy as np


def atomic_json_write(value, path):
    temporary = path + ".tmp"
    with open(temporary, "w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def velocity_kph(vehicle):
    value = vehicle.get_velocity()
    return math.sqrt(value.x ** 2 + value.y ** 2 + value.z ** 2) * 3.6


def cleanup_environment(env):
    try:
        world = env.world
        client = env.client
        ids = set()
        for name in ("sensor_list", "actor_list", "walker_list"):
            for value in list(getattr(env, name, [])):
                actor_id = getattr(value, "id", value)
                if actor_id is not None:
                    ids.add(int(actor_id))
        live = {int(actor.id): actor for actor in world.get_actors()}
        targets = [live[actor_id] for actor_id in ids if actor_id in live]
        for actor in targets:
            if actor.type_id.startswith("sensor.") and hasattr(actor, "stop"):
                try:
                    actor.stop()
                except Exception:
                    pass
        if targets:
            carla = __import__("carla")
            client.apply_batch([carla.command.DestroyActor(actor.id) for actor in targets])
            time.sleep(0.2)
    except Exception:
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--route-file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()
    if args.steps <= 0:
        raise ValueError("steps must be positive")

    project_root = os.path.abspath(args.project_root)
    route_file = os.path.abspath(args.route_file)
    output = os.path.abspath(args.output)
    os.environ["CARLA_PAPER_PROTOCOL"] = "1"
    os.environ["CARLA_NUMBER_OF_PEDESTRIANS"] = "0"
    os.environ["CARLA_NUMBER_OF_VEHICLES"] = "0"
    os.environ["CARLA_VISUAL_DISPLAY"] = "0"
    os.environ["CARLA_ROUTE_LAPS"] = "3"
    os.environ["CARLA_ROUTE_FILE"] = route_file
    os.chdir(project_root)
    sys.path.insert(0, project_root)

    from simulation.connection import ClientConnection
    from simulation.environment import CarlaEnvironment

    client, world = ClientConnection("Town07").setup()
    if bool(world.get_settings().synchronous_mode):
        raise RuntimeError("smoke requires asynchronous CARLA")
    env = CarlaEnvironment(
        client,
        world,
        "Town07",
        checkpoint_frequency=None,
        progress_reward_scale=0.0,
        terminal_penalty=10.0,
        max_simulation_seconds=60.0,
    )
    result = {
        "format": "paper-protocol-temporal-semantics-smoke-v1",
        "training_or_update_performed": False,
        "synchronous_mode": bool(world.get_settings().synchronous_mode),
        "records": [],
    }
    atomic_json_write(result, output)
    try:
        observation = env.reset(force_route_start=True)
        if observation is None or env.image_frame is None:
            raise RuntimeError("reset did not return a frame-tagged observation")
        for index in range(args.steps):
            input_frame = int(env.image_frame)
            world_before = int(world.get_snapshot().frame)
            transition = env.step(np.array([0.5, 0.0], dtype=np.float32))
            if transition is None:
                raise RuntimeError("step returned None")
            observation, reward, done, _info = transition
            returned_frame = int(env.image_frame)
            world_after = int(world.get_snapshot().frame)
            navigation = observation[1]
            record = {
                "step": index + 1,
                "input_camera_frame": input_frame,
                "returned_camera_frame": returned_frame,
                "camera_frame_delta": returned_frame - input_frame,
                "world_frame_before": world_before,
                "world_frame_after": world_after,
                "world_frame_delta": world_after - world_before,
                "navigation_applied_throttle": float(navigation[0]),
                "navigation_velocity_kph": float(navigation[1]),
                "navigation_applied_steer": float(navigation[2]),
                "environment_applied_throttle": float(env.throttle),
                "environment_applied_steer": float(env.previous_steer),
                "reward": float(reward),
                "done": bool(done),
                "termination_reason": env.termination_reason,
                "camera_queue_depth": (
                    len(env.camera_obj.front_camera)
                    if env.camera_obj is not None
                    else 0
                ),
            }
            if env.vehicle is not None and getattr(env.vehicle, "is_alive", False):
                control = env.vehicle.get_control()
                record["vehicle_control_steer"] = float(control.steer)
                record["vehicle_control_throttle"] = float(control.throttle)
                record["vehicle_velocity_kph_at_return"] = float(velocity_kph(env.vehicle))
            result["records"].append(record)
            if done:
                break

        records = result["records"]
        if not records:
            raise RuntimeError("smoke produced no transitions")
        camera_deltas = [record["camera_frame_delta"] for record in records]
        world_deltas = [record["world_frame_delta"] for record in records]
        nav_control_errors = [
            max(
                abs(record["navigation_applied_steer"] - record["environment_applied_steer"]),
                abs(record["navigation_applied_throttle"] - record["environment_applied_throttle"]),
            )
            for record in records
        ]
        result["summary"] = {
            "steps": len(records),
            "strictly_increasing_camera_frames": all(value > 0 for value in camera_deltas),
            "camera_frame_delta_min": int(min(camera_deltas)),
            "camera_frame_delta_max": int(max(camera_deltas)),
            "world_frame_delta_min": int(min(world_deltas)),
            "world_frame_delta_max": int(max(world_deltas)),
            "camera_queue_depth_max": int(max(record["camera_queue_depth"] for record in records)),
            "navigation_control_error_max": float(max(nav_control_errors)),
            "termination_reason": records[-1]["termination_reason"],
        }
        atomic_json_write(result, output)
        if not result["summary"]["strictly_increasing_camera_frames"]:
            raise RuntimeError("camera frames are not strictly increasing")
        if result["summary"]["camera_queue_depth_max"] > 1:
            raise RuntimeError("latest-only camera queue exceeded one sample")
        if result["summary"]["navigation_control_error_max"] > 1e-6:
            raise RuntimeError("navigation control differs from applied control")
        print("TEMPORAL_SEMANTICS_SMOKE_PASSED {}".format(output), flush=True)
        return 0
    finally:
        cleanup_environment(env)


if __name__ == "__main__":
    sys.exit(main())
