#!/usr/bin/env python3
"""Town07 PPO trainer with update-boundary strong checkpoints."""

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

CHECKPOINT_FORMAT = "paper-protocol-ppo-v4"
RUN_MANIFEST_FORMAT = "paper-protocol-ppo-run-v4"
CAMERA_PREPROCESSING = (
    "carla-bgra-bytes-to-rgb-uint8-hwc+rgb-hwc-to-float32-chw-div255-v1"
)
OBSERVATION_SEMANTICS = (
    "throttle,normalized_velocity,previous_steer,signed_normalized_distance,signed_normalized_angle"
)
TEMPORAL_SEMANTICS = (
    "latest-only-camera+async-control-confirmed-world-tick+strict-post-action-frame+post-frame-state-reward-v2"
)
RESUME_INVARIANT_ARGUMENTS = (
    "town",
    "seed",
    "episode_length",
    "episodes_per_update",
    "ppo_epochs",
    "action_std_initial",
    "action_std_after_switch",
    "action_std_switch_timestep",
    "route_laps",
    "progress_reward_scale",
    "checkpoint_frequency",
    "terminal_penalty",
    "speed_margin_penalty_scale",
    "lane_deviation_penalty_scale",
    "heading_error_penalty_scale",
    "max_simulation_seconds",
    "route_start_replay_frequency",
    "start_sampling_mode",
    "stratified_start_counts",
)

START_STRATA = ("start0", "history", "frontier")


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
    """Destroy each still-live actor at most once through a batch command."""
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
            client.apply_batch([__import__("carla").command.DestroyActor(actor.id) for actor in targets])
            time.sleep(0.2)
        for name in ("sensor_list", "actor_list", "walker_list"):
            value = getattr(env, name, None)
            if hasattr(value, "clear"):
                value.clear()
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
    selection_quality,
):
    assert_empty_buffer(agent.memory)
    return {
        "format": CHECKPOINT_FORMAT,
        "observation_semantics": OBSERVATION_SEMANTICS,
        "camera_preprocessing": CAMERA_PREPROCESSING,
        "temporal_semantics": TEMPORAL_SEMANTICS,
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
        "selection_quality": list(selection_quality),
    }


def infer_reason(env, reward, route_target):
    explicit_reason = getattr(env, "termination_reason", None)
    if explicit_reason:
        return explicit_reason
    if env.current_waypoint_index >= route_target:
        return "route_complete"
    collision_history = getattr(env, "collision_history", None)
    if collision_history:
        return "collision"
    if env.distance_from_center > env.max_distance_from_center:
        return "offroad"
    if env.velocity > env.max_speed:
        return "overspeed"
    if env.episode_simulation_seconds >= env.max_simulation_seconds:
        return "timeout"
    if reward < 0 and env.velocity < 1.0:
        return "stall"
    if reward < 0:
        return "terminal"
    return "unknown"


def checkpoint_quality(episode_metrics, episodes_per_update):
    window = episode_metrics[-episodes_per_update:]
    if not window:
        return (float("-inf"),) * 4
    replay_window = [
        record for record in window if record.get("route_start_replay") is True
    ]
    scoring_window = replay_window or window
    completions = [
        float(record["route_completion"]) for record in scoring_window
    ]
    success_rate = sum(
        record["termination_reason"] == "route_complete"
        for record in scoring_window
    ) / float(len(scoring_window))
    return (
        success_rate,
        max(completions),
        float(np.mean(completions)),
        float(np.mean([record["reward"] for record in scoring_window])),
    )


def best_checkpoint_quality(episode_metrics, episodes_per_update):
    qualities = [
        checkpoint_quality(episode_metrics[:end], episodes_per_update)
        for end in range(
            episodes_per_update,
            len(episode_metrics) + 1,
            episodes_per_update,
        )
    ]
    return max(qualities or [(float("-inf"),) * 4])


def validate_resume_arguments(saved_arguments, current_arguments):
    mismatches = {}
    for name in RESUME_INVARIANT_ARGUMENTS:
        saved = saved_arguments.get(name)
        if name == "start_sampling_mode" and name not in saved_arguments:
            saved = "legacy"
        if name == "stratified_start_counts" and name not in saved_arguments:
            saved = "3,3,4"
        if name == "route_start_replay_frequency" and name not in saved_arguments:
            # Legacy v3 checkpoints predate route-start replay. The first
            # migrated run records the value, and later resumes enforce it.
            continue
        if name == "speed_margin_penalty_scale" and name not in saved_arguments:
            if getattr(current_arguments, name) == 0.0:
                continue
        if name == "heading_error_penalty_scale" and name not in saved_arguments:
            if getattr(current_arguments, name) == 0.0:
                continue
        current = getattr(current_arguments, name)
        if (
            getattr(current_arguments, "allow_start_schedule_migration", False)
            and getattr(current_arguments, "start_sampling_mode", "legacy") == "stratified"
            and name in (
                "route_start_replay_frequency",
                "start_sampling_mode",
                "stratified_start_counts",
            )
        ):
            continue
        if saved != current:
            mismatches[name] = {"checkpoint": saved, "requested": current}
    if mismatches:
        raise ValueError(
            "resume protocol arguments differ: {}".format(
                json.dumps(mismatches, sort_keys=True)
            )
        )


def should_replay_route_start(next_episode, frequency):
    return frequency > 0 and next_episode % frequency == 0


def parse_stratified_start_counts(value):
    try:
        counts = tuple(int(part.strip()) for part in value.split(","))
    except (AttributeError, TypeError, ValueError):
        raise ValueError(
            "stratified start counts must be three comma-separated integers"
        )
    if len(counts) != 3 or any(count < 0 for count in counts):
        raise ValueError(
            "stratified start counts must be three non-negative integers"
        )
    return counts


def build_stratified_start_schedule(counts):
    """Interleave start0/history/frontier episodes within one PPO update."""
    remaining = dict(zip(START_STRATA, counts))
    schedule = []
    while any(remaining.values()):
        for stratum in START_STRATA:
            if remaining[stratum] > 0:
                schedule.append(stratum)
                remaining[stratum] -= 1
    return schedule


def historical_coverage_limit(episode_metrics, route_target):
    indices = [
        int(record.get("current_waypoint_index", 0))
        for record in episode_metrics
    ]
    return min(max(indices or [0]), int(route_target))


def select_historical_start(
    coverage_limit,
    checkpoint_frequency,
    history_ordinal,
    history_count,
    update_index,
    excluded_starts=(),
):
    """Choose one rotating point from each historical route stratum."""
    if history_count <= 0 or checkpoint_frequency <= 0:
        return 0
    excluded_starts = {int(value) for value in excluded_starts}
    candidates = [
        value
        for value in range(
            int(checkpoint_frequency),
            max(int(coverage_limit), int(checkpoint_frequency)),
            int(checkpoint_frequency),
        )
        if value not in excluded_starts
    ]
    if not candidates:
        return 0
    ordinal = min(max(int(history_ordinal), 0), int(history_count) - 1)
    lower = ordinal * len(candidates) // int(history_count)
    upper = (ordinal + 1) * len(candidates) // int(history_count)
    bucket = candidates[lower:upper] or candidates
    return int(bucket[int(update_index) % len(bucket)])


def update_stratum_summary(records):
    total_steps = float(sum(int(record["steps"]) for record in records))
    summary = {}
    for stratum in START_STRATA:
        selected = [record for record in records if record["start_stratum"] == stratum]
        steps = sum(int(record["steps"]) for record in selected)
        summary[stratum] = {
            "episodes": len(selected),
            "steps": steps,
            "timestep_fraction": steps / total_steps if total_steps else 0.0,
        }
    return summary


def training_stop_reason(
    timestep, updates, starting_updates, total_timesteps, max_additional_updates
):
    if int(timestep) >= int(total_timesteps):
        return "total_timesteps"
    if (
        max_additional_updates is not None
        and int(updates) - int(starting_updates) >= int(max_additional_updates)
    ):
        return "max_additional_updates"
    return None


def validate_checkpoint_contract(checkpoint):
    if checkpoint.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(
            "resume requires a {} checkpoint".format(CHECKPOINT_FORMAT)
        )
    if checkpoint.get("observation_semantics") != OBSERVATION_SEMANTICS:
        raise ValueError("checkpoint observation semantics differ from this trainer")
    if checkpoint.get("camera_preprocessing") != CAMERA_PREPROCESSING:
        raise ValueError("checkpoint camera preprocessing differs from this trainer")
    if checkpoint.get("temporal_semantics") != TEMPORAL_SEMANTICS:
        raise ValueError("checkpoint temporal semantics differ from this trainer")


def configure_ppo_epochs(agent, ppo_epochs):
    if int(ppo_epochs) <= 0:
        raise ValueError("PPO epochs must be positive")
    agent.n_updates_per_iteration = int(ppo_epochs)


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
    parser.add_argument("--episode-length", type=int, default=200000)
    parser.add_argument("--episodes-per-update", type=int, default=10)
    parser.add_argument("--ppo-epochs", type=int, default=7)
    parser.add_argument("--action-std-initial", type=float, default=0.2)
    parser.add_argument("--action-std-after-switch", type=float, default=0.1)
    parser.add_argument("--action-std-switch-timestep", type=int, default=1000000)
    parser.add_argument("--route-laps", type=int, default=3)
    parser.add_argument("--progress-reward-scale", type=float, default=0.0)
    parser.add_argument("--checkpoint-frequency", type=int, default=100)
    parser.add_argument("--terminal-penalty", type=float, default=10.0)
    parser.add_argument(
        "--speed-margin-penalty-scale", type=float, default=0.0
    )
    parser.add_argument(
        "--lane-deviation-penalty-scale", type=float, default=0.0
    )
    parser.add_argument(
        "--heading-error-penalty-scale", type=float, default=0.0
    )
    parser.add_argument("--max-simulation-seconds", type=float, default=900.0)
    parser.add_argument("--route-start-replay-frequency", type=int, default=0)
    parser.add_argument(
        "--start-sampling-mode",
        choices=("legacy", "stratified"),
        default="legacy",
    )
    parser.add_argument(
        "--stratified-start-counts",
        default="3,3,4",
        help="start0,history,frontier episode counts per PPO update",
    )
    parser.add_argument("--allow-start-schedule-migration", action="store_true")
    parser.add_argument("--max-additional-updates", type=int)
    args = parser.parse_args()

    stratified_start_counts = parse_stratified_start_counts(
        args.stratified_start_counts
    )

    if args.episodes_per_update != 10:
        raise ValueError("paper main protocol requires 10 complete episodes per update")
    if args.ppo_epochs <= 0:
        raise ValueError("PPO epochs must be positive")
    if args.episode_length <= 0:
        raise ValueError("episode step safety limit must be positive")
    if args.checkpoint_frequency <= 0:
        raise ValueError("checkpoint frequency must be positive")
    if args.terminal_penalty <= 0:
        raise ValueError("terminal penalty must be positive")
    if args.speed_margin_penalty_scale < 0:
        raise ValueError("speed margin penalty scale cannot be negative")
    if args.lane_deviation_penalty_scale < 0:
        raise ValueError("lane deviation penalty scale cannot be negative")
    if args.heading_error_penalty_scale < 0:
        raise ValueError("heading error penalty scale cannot be negative")
    if args.max_simulation_seconds <= 0:
        raise ValueError("maximum simulation seconds must be positive")
    if args.route_start_replay_frequency < 0:
        raise ValueError("route-start replay frequency cannot be negative")
    if (
        args.start_sampling_mode == "stratified"
        and sum(stratified_start_counts) != args.episodes_per_update
    ):
        raise ValueError(
            "stratified start counts must sum to episodes per update"
        )
    if args.max_additional_updates is not None and args.max_additional_updates <= 0:
        raise ValueError("maximum additional updates must be positive")
    project_root = os.path.abspath(args.project_root)
    output_dir = os.path.abspath(args.output_dir)
    route_file = os.path.abspath(args.route_file)
    os.makedirs(output_dir, exist_ok=True)
    os.environ["CARLA_PAPER_PROTOCOL"] = "1"
    os.environ["CARLA_NUMBER_OF_PEDESTRIANS"] = "0"
    os.environ['CARLA_NUMBER_OF_VEHICLES'] = '0'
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
    env = CarlaEnvironment(
        client,
        world,
        args.town,
        checkpoint_frequency=args.checkpoint_frequency,
        progress_reward_scale=args.progress_reward_scale,
        terminal_penalty=args.terminal_penalty,
        speed_margin_penalty_scale=args.speed_margin_penalty_scale,
        lane_deviation_penalty_scale=args.lane_deviation_penalty_scale,
        heading_error_penalty_scale=args.heading_error_penalty_scale,
        max_simulation_seconds=args.max_simulation_seconds,
    )
    encoder = EncodeState(LATENT_DIM)
    agent = PPOAgent(args.town, args.action_std_initial)
    configure_ppo_epochs(agent, args.ppo_epochs)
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
        validate_checkpoint_contract(resume)
        validate_resume_arguments(resume.get("arguments", {}), args)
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
    starting_updates = updates
    stop_reason = None

    vae_model_path = os.path.join(
        project_root, "autoencoder", "model", "var_encoder_model.pth"
    )
    manifest = {
        "format": RUN_MANIFEST_FORMAT,
        "observation_semantics": OBSERVATION_SEMANTICS,
        "camera_preprocessing": CAMERA_PREPROCESSING,
        "temporal_semantics": TEMPORAL_SEMANTICS,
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
        "effective_stratified_start_counts": {
            name: count for name, count in zip(START_STRATA, stratified_start_counts)
        },
        "resume_sha256": sha256(args.resume) if args.resume else None,
        "vae_model_path": vae_model_path,
        "vae_model_sha256": sha256(vae_model_path),
    }
    atomic_json_write(manifest, os.path.join(output_dir, "run_manifest.json"))
    metrics_path = os.path.join(output_dir, "episode_metrics.json")
    latest_path = os.path.join(output_dir, "latest.pt")
    best_path = os.path.join(output_dir, "best.pt")
    best_quality = best_checkpoint_quality(
        episode_metrics, args.episodes_per_update
    )

    try:
        while True:
            scheduled_start_waypoint = None
            if args.start_sampling_mode == "legacy":
                route_start_replay = should_replay_route_start(
                    episode + 1, args.route_start_replay_frequency
                )
                start_stratum = "start0" if route_start_replay else "frontier"
                observation = env.reset(force_route_start=route_start_replay)
            else:
                schedule = build_stratified_start_schedule(stratified_start_counts)
                batch_slot = episode % args.episodes_per_update
                start_stratum = schedule[batch_slot]
                route_start_replay = start_stratum == "start0"
                if start_stratum == "start0":
                    scheduled_start_waypoint = 0
                    observation = env.reset(force_route_start=True)
                elif start_stratum == "history":
                    route_size = len(env.route_waypoints)
                    route_target = env.route_laps * route_size - 2
                    coverage_limit = historical_coverage_limit(
                        episode_metrics, route_target
                    )
                    history_slots = [
                        index
                        for index, value in enumerate(schedule)
                        if value == "history"
                    ]
                    history_ordinal = history_slots.index(batch_slot)
                    scheduled_start_waypoint = select_historical_start(
                        coverage_limit,
                        env.checkpoint_frequency,
                        history_ordinal,
                        stratified_start_counts[1],
                        updates,
                        excluded_starts=(env.checkpoint_waypoint_index,),
                    )
                    observation = env.reset(
                        start_waypoint_index=scheduled_start_waypoint,
                        update_curriculum=False,
                    )
                else:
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

            if not done:
                agent.memory.dones[-1] = True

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
                    else "episode_step_safety_limit"
                ),
                "wall_seconds": wall_seconds,
                "simulation_seconds": float(env.episode_simulation_seconds),
                "control_frequency_hz": steps / wall_seconds if wall_seconds else 0.0,
                "action_std": action_std,
                "route_start_replay": bool(route_start_replay),
                "start_stratum": start_stratum,
                "scheduled_start_waypoint_index": scheduled_start_waypoint,
                "update_batch_slot": (episode - 1) % args.episodes_per_update,
                "episode_start_waypoint_index": int(
                    env.episode_start_waypoint_index
                ),
            }
            episode_metrics.append(record)
            atomic_json_write(episode_metrics, metrics_path)
            print(
                "TRAIN_EPISODE town={} episode={} timestep={} reward={:.3f} "
                    "completion={:.4f} reason={} start_waypoint={} stratum={} replay={}".format(
                    args.town,
                    episode,
                    timestep,
                    current_reward,
                    record["route_completion"],
                    record["termination_reason"],
                    record["episode_start_waypoint_index"],
                    record["start_stratum"],
                    record["route_start_replay"],
                ),
                flush=True,
            )

            if episode % args.episodes_per_update == 0:
                stratum_summary = update_stratum_summary(
                    episode_metrics[-args.episodes_per_update:]
                )
                print(
                    "PPO_UPDATE_STRATA update={} summary={}".format(
                        updates + 1,
                        json.dumps(stratum_summary, sort_keys=True),
                    ),
                    flush=True,
                )
                debug_buffer_path = os.environ.get("CARLA_DEBUG_FIRST_BUFFER")
                if debug_buffer_path and updates == 0:
                    atomic_torch_save(
                        {
                            "format": "paper-protocol-ppo-debug-buffer-v1",
                            "buffer": buffer_state(agent.memory),
                            "policy_state_dict": agent.policy.state_dict(),
                            "old_policy_state_dict": agent.old_policy.state_dict(),
                            "timestep": timestep,
                            "episode": episode,
                        },
                        debug_buffer_path,
                    )
                    print("PPO_DEBUG_BUFFER_SAVED {}".format(debug_buffer_path), flush=True)
                agent.learn()
                updates += 1
                milestone_bucket = timestep // 100000
                write_milestone = (
                    updates == 1 or milestone_bucket > last_milestone_bucket
                )
                if write_milestone:
                    last_milestone_bucket = milestone_bucket
                current_quality = checkpoint_quality(
                    episode_metrics, args.episodes_per_update
                )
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
                    current_quality,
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
                if current_quality > best_quality:
                    best_quality = current_quality
                    atomic_torch_save(checkpoint, best_path)
                print(
                    "PPO_UPDATE_COMPLETE update={} episode={} timestep={} checkpoint={}".format(
                        updates, episode, timestep, latest_path
                    ),
                    flush=True,
                )
                stop_reason = training_stop_reason(
                    timestep,
                    updates,
                    starting_updates,
                    args.total_timesteps,
                    args.max_additional_updates,
                )
                if stop_reason:
                    break
    finally:
        cleanup_environment(env)

    print(
        "TRAINING_STOP_CONDITION_REACHED reason={} timestep={} episode={} updates={}".format(
            stop_reason, timestep, episode, updates
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
