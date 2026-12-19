#!/usr/bin/env python3
"""Record a bounded, demo-only author-policy GIF after the control loop.

This entry point deliberately keeps demo artifacts separate from formal
evaluation. RGB frames are retained in a bounded in-memory deque and encoded
only after driving has stopped, so synchronous disk/video encoding cannot slow
the asynchronous CARLA control loop.
"""

import argparse
import collections
import hashlib
import json
import os
import random
import sys
import threading
import time

import numpy as np
import torch
from PIL import Image, ImageDraw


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
    """Destroy each still-live actor at most once."""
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
            value = getattr(env, name, None)
            if hasattr(value, "clear"):
                value.clear()
    except Exception:
        pass


def termination_reason(env, reward, route_target):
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


def encode_gif(frames, output_path, frame_duration_ms, label):
    images = []
    for frame_id, array in frames:
        image = Image.fromarray(array, mode="RGB")
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, image.width, 24), fill=(0, 0, 0))
        draw.text((8, 6), "{} | CARLA frame {}".format(label, frame_id), fill=(255, 255, 255))
        images.append(image)
    if not images:
        raise RuntimeError("demo camera produced no frames")
    temporary = output_path + ".tmp.gif"
    images[0].save(
        temporary,
        format="GIF",
        save_all=True,
        append_images=images[1:],
        duration=frame_duration_ms,
        loop=0,
        optimize=False,
    )
    os.replace(temporary, output_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--town", required=True, choices=["Town02", "Town07"])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-gif", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--track", required=True, choices=["source-faithful", "paper-protocol"])
    parser.add_argument("--route-file")
    parser.add_argument("--route-laps", type=int, default=3)
    parser.add_argument("--episode-length", type=int, default=7500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--action-std", type=float, default=0.2)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=270)
    parser.add_argument("--sensor-tick", type=float, default=0.1)
    parser.add_argument("--max-frames", type=int, default=300)
    args = parser.parse_args()

    if args.max_frames < 1:
        raise ValueError("max-frames must be positive")
    project_root = os.path.abspath(args.project_root)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_gif)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    os.environ["CARLA_VISUAL_DISPLAY"] = "0"
    if args.track == "paper-protocol":
        if not args.route_file:
            raise ValueError("paper-protocol demo requires --route-file")
        os.environ["CARLA_PAPER_PROTOCOL"] = "1"
        os.environ["CARLA_NUMBER_OF_VEHICLES"] = "0"
        os.environ["CARLA_NUMBER_OF_PEDESTRIANS"] = "0"
        os.environ["CARLA_ROUTE_LAPS"] = str(args.route_laps)
        os.environ["CARLA_ROUTE_FILE"] = os.path.abspath(args.route_file)

    os.chdir(project_root)
    sys.path.insert(0, project_root)
    from encoder_init import EncodeState
    from networks.on_policy.ppo.agent import PPOAgent
    from parameters import LATENT_DIM
    from simulation.connection import ClientConnection, carla
    from simulation.environment import CarlaEnvironment

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    state = torch.load(args.checkpoint, map_location="cpu")
    if isinstance(state, dict) and "old_policy_state_dict" in state:
        old_policy_state = state["old_policy_state_dict"]
        policy_state = state["policy_state_dict"]
        effective_action_std = float(state["action_std"])
        checkpoint_arguments = state.get("arguments", {})
    else:
        old_policy_state = state
        policy_state = state
        effective_action_std = float(args.action_std)
        checkpoint_arguments = {}

    client, world = ClientConnection(args.town).setup()
    env = CarlaEnvironment(
        client,
        world,
        args.town,
        checkpoint_frequency=None,
        progress_reward_scale=float(
            checkpoint_arguments.get("progress_reward_scale", 0.0)
        ),
        terminal_penalty=float(checkpoint_arguments.get("terminal_penalty", 10.0)),
        speed_margin_penalty_scale=float(
            checkpoint_arguments.get("speed_margin_penalty_scale", 0.0)
        ),
        lane_deviation_penalty_scale=float(
            checkpoint_arguments.get("lane_deviation_penalty_scale", 0.0)
        ),
        heading_error_penalty_scale=float(
            checkpoint_arguments.get("heading_error_penalty_scale", 0.0)
        ),
    )
    encoder = EncodeState(LATENT_DIM)
    agent = PPOAgent(args.town, effective_action_std)
    agent.old_policy.load_state_dict(old_policy_state, strict=True)
    agent.policy.load_state_dict(policy_state, strict=True)
    agent.old_policy.eval()
    agent.policy.eval()

    frames = collections.deque(maxlen=args.max_frames)
    frame_lock = threading.Lock()
    camera = None
    total_callbacks = [0]
    started = time.time()
    record = {
        "format": "carla-author-policy-demo-v1",
        "role": "demo-only; metrics are not part of formal evaluation",
        "track": args.track,
        "town": args.town,
        "seed": args.seed,
        "checkpoint": os.path.abspath(args.checkpoint),
        "checkpoint_sha256": sha256(args.checkpoint),
        "checkpoint_format": state.get("format") if isinstance(state, dict) else None,
        "checkpoint_timestep": state.get("timestep") if isinstance(state, dict) else None,
        "checkpoint_episode": state.get("episode") if isinstance(state, dict) else None,
        "checkpoint_updates": state.get("updates") if isinstance(state, dict) else None,
        "actor_action": "deterministic_mean",
        "vae_latent": "frozen_encoder_mean",
        "action_std": effective_action_std,
        "output_gif": os.path.abspath(args.output_gif),
        "video_encoding_in_control_loop": False,
    }

    try:
        observation = env.reset()
        if observation is None:
            raise RuntimeError("environment reset returned None")

        camera_bp = world.get_blueprint_library().find("sensor.camera.rgb")
        camera_bp.set_attribute("image_size_x", str(args.width))
        camera_bp.set_attribute("image_size_y", str(args.height))
        camera_bp.set_attribute("fov", "100")
        camera_bp.set_attribute("sensor_tick", str(args.sensor_tick))
        camera = world.spawn_actor(
            camera_bp,
            carla.Transform(
                carla.Location(x=-5.5, z=2.8),
                carla.Rotation(pitch=-12.0),
            ),
            attach_to=env.vehicle,
        )
        env.sensor_list.append(camera)

        def on_image(image):
            total_callbacks[0] += 1
            data = np.frombuffer(image.raw_data, dtype=np.uint8)
            data = data.reshape((image.height, image.width, 4))[:, :, :3]
            rgb = data[:, :, ::-1].copy()
            frame_id = int(getattr(image, "frame", getattr(image, "frame_number", -1)))
            with frame_lock:
                frames.append((frame_id, rgb))

        camera.listen(on_image)
        observation = encoder.process(observation)
        reward_total = 0.0
        done = False
        last_reward = 0.0
        info = [0.0, 0.0]
        steps = 0
        for _ in range(args.episode_length):
            action = agent.get_action(observation, train=False, deterministic=True)
            transition = env.step(action)
            if transition is None:
                raise RuntimeError("environment step returned None")
            next_observation, reward, done, info = transition
            last_reward = float(reward)
            reward_total += last_reward
            steps += 1
            if done:
                break
            observation = encoder.process(next_observation)

        route_size = len(env.route_waypoints)
        route_laps = int(getattr(env, "route_laps", 1))
        route_target = route_laps * route_size - 2
        record.update(
            {
                "steps": steps,
                "reward": reward_total,
                "route_laps": route_laps,
                "route_waypoints": route_size,
                "route_completion": min(
                    max(int(env.current_waypoint_index) / float(route_target), 0.0), 1.0
                ),
                "termination_reason": termination_reason(env, last_reward, route_target),
                "center_lane_deviation": float(info[1]),
            }
        )
    finally:
        if camera is not None and getattr(camera, "is_alive", False):
            try:
                camera.stop()
            except Exception:
                pass
        cleanup_environment(env)

    with frame_lock:
        retained = list(frames)
    encode_started = time.time()
    encode_gif(
        retained,
        os.path.abspath(args.output_gif),
        max(int(round(args.sensor_tick * 1000.0)), 20),
        "{} {}".format(args.track, args.town),
    )
    record.update(
        {
            "camera_callbacks": total_callbacks[0],
            "frames_retained": len(retained),
            "frames_dropped_by_bound": max(total_callbacks[0] - len(retained), 0),
            "control_and_capture_wall_seconds": encode_started - started,
            "post_control_encode_wall_seconds": time.time() - encode_started,
            "gif_sha256": sha256(args.output_gif),
            "gif_bytes": os.path.getsize(args.output_gif),
        }
    )
    atomic_json_write(record, os.path.abspath(args.output_json))
    print("AUTHOR_POLICY_DEMO_COMPLETE {}".format(args.output_gif), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
