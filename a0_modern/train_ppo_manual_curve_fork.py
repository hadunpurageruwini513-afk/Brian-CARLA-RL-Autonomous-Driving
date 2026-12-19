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

CHECKPOINT_FORMAT = "paper-protocol-ppo-manual-curve-fork-v4"
FORK_SOURCE_FORMAT = "paper-protocol-ppo-manual-balanced-v3"
RUN_MANIFEST_FORMAT = "paper-protocol-ppo-manual-curve-fork-run-v4"
CAMERA_PREPROCESSING = (
    "carla-bgra-bytes-to-rgb-uint8-hwc+rgb-hwc-to-float32-chw-div255-v1"
)
OBSERVATION_SEMANTICS = (
    "applied_throttle,velocity,applied_steer,normalized_distance,signed_normalized_angle"
)
TEMPORAL_SEMANTICS = (
    "latest-only-camera+action-then-strict-new-frame+post-frame-state-reward-v1"
)
RESUME_INVARIANT_ARGUMENTS = (
    "town",
    "seed",
    "episode_length",
    "episodes_per_update",
    "action_std_initial",
    "action_std_after_switch",
    "action_std_switch_timestep",
    "route_laps",
    "progress_reward_scale",
    "checkpoint_frequency",
    "terminal_penalty",
    "max_simulation_seconds",
    "route_start_replay_frequency",
    "enable_adaptive_kl",
    "beta_kl",
    "lambda_curv",
    "expert_policy_path",
    "enable_dual_stream",
    "arbitration_gain",
    "max_arbitration_alpha",
    "enable_guardrail_clamp",
    "curriculum_plan_sha256",
    "stage_control_file",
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
        "risk_severity": list(memory.risk_severity),
    }


def assert_empty_buffer(memory):
    sizes = {
        "observation": len(memory.observation),
        "actions": len(memory.actions),
        "log_probs": len(memory.log_probs),
        "rewards": len(memory.rewards),
        "dones": len(memory.dones),
        "risk_severity": len(memory.risk_severity),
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
    stage_state,
    fork_lineage,
    selection_start_episode,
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
        "fork_lineage": fork_lineage,
        "selection_start_episode": int(selection_start_episode),
        "curriculum_plan_sha256": args.curriculum_plan_sha256,
        "manual_curriculum": {
            "current_stage": stage_state["current_stage"],
            "episode_counts": dict(stage_state["episode_counts"]),
            "events": list(stage_state["events"]),
        },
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


def scene_risk(env):
    """Measured road curvature and vehicle-instability risk in [0, 1]."""
    curvature = 0.0
    route = getattr(env, "route_waypoints", None)
    if route and len(route) > 10:
        index = int(env.current_waypoint_index) % len(route)
        yaw_now = float(route[index].transform.rotation.yaw)
        yaw_ahead = float(route[(index + 10) % len(route)].transform.rotation.yaw)
        yaw_change = (yaw_ahead - yaw_now + 180.0) % 360.0 - 180.0
        curvature = min(abs(yaw_change) / 30.0, 1.0)
    heading = min(abs(float(getattr(env, "angle", 0.0))) / np.deg2rad(20.0), 1.0)
    lane_limit = max(float(getattr(env, "max_distance_from_center", 3.0)), 1e-6)
    lateral = min(abs(float(getattr(env, "distance_from_center", 0.0))) / lane_limit, 1.0)
    return float(np.clip(0.5 * curvature + 0.25 * heading + 0.25 * lateral, 0.0, 1.0))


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


def validate_resume_arguments(saved_arguments, current_arguments, allow_plan_fork=False):
    mismatches = {}
    for name in RESUME_INVARIANT_ARGUMENTS:
        if allow_plan_fork and name in ("curriculum_plan_sha256", "stage_control_file"):
            continue
        saved = saved_arguments.get(name)
        if name == "route_start_replay_frequency" and name not in saved_arguments:
            # Legacy v3 checkpoints predate route-start replay. The first
            # migrated run records the value, and later resumes enforce it.
            continue
        current = getattr(current_arguments, name)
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


def load_curriculum_plan(path, route_sha256, route_size):
    with open(path, "r", encoding="utf-8") as handle:
        plan = json.load(handle)
    if plan.get("format") != "town07-ppo-manual-curriculum-v2":
        raise ValueError("unexpected curriculum plan format")
    if plan.get("route_sha256") != route_sha256:
        raise ValueError("curriculum route hash differs from requested route")
    if plan.get("stage_order") != ["straight", "curve", "full"]:
        raise ValueError("manual stage order must be straight, curve, full")
    if plan.get("stage_transition") != "manual_only_at_ppo_update_boundary":
        raise ValueError("unexpected manual stage transition contract")
    for key in ("straight_segments", "curve_segments", "full_segments"):
        segments = plan.get(key)
        if not isinstance(segments, list) or not segments:
            raise ValueError("empty curriculum phase: {}".format(key))
        for segment in segments:
            start = int(segment["start"])
            end = segment.get("end")
            if not 0 <= start < route_size:
                raise ValueError("curriculum start outside route: {}".format(start))
            if end is not None and not start < int(end) < route_size:
                raise ValueError("curriculum end outside segment: {}".format(end))
            if key == "full_segments" and (start != 0 or end is not None):
                raise ValueError("full stage must start at route waypoint 0")
            if key != "full_segments" and end is None:
                raise ValueError("a practice segment requires an end waypoint")
    return plan


def read_requested_stage(path):
    with open(path, "r", encoding="utf-8") as handle:
        requested = handle.read().strip()
    if requested not in ("straight", "curve", "full"):
        raise ValueError("stage control file must contain straight, curve, or full")
    return requested


def select_curriculum_segment(plan, stage, stage_episode_count):
    segments = plan[stage + "_segments"]
    return segments[stage_episode_count % len(segments)]


def validate_next_stage(stage_order, current_stage, requested_stage):
    if requested_stage == current_stage:
        return False
    if stage_order.index(requested_stage) != stage_order.index(current_stage) + 1:
        raise ValueError("manual stages must advance straight -> curve -> full")
    return True


def validate_checkpoint_contract(checkpoint, source_fork=False):
    expected_format = FORK_SOURCE_FORMAT if source_fork else CHECKPOINT_FORMAT
    if checkpoint.get("format") != expected_format:
        raise ValueError(
            "checkpoint format must be {}".format(expected_format)
        )
    if checkpoint.get("observation_semantics") != OBSERVATION_SEMANTICS:
        raise ValueError("checkpoint observation semantics differ from this trainer")
    if checkpoint.get("camera_preprocessing") != CAMERA_PREPROCESSING:
        raise ValueError("checkpoint camera preprocessing differs from this trainer")
    if checkpoint.get("temporal_semantics") != TEMPORAL_SEMANTICS:
        raise ValueError("checkpoint temporal semantics differ from this trainer")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--town", required=True, choices=["Town02", "Town07"])
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--route-file", required=True)
    parser.add_argument("--total-timesteps", type=int, required=True)
    parser.add_argument("--resume")
    parser.add_argument("--fork-from", help="full-state fork from a v3 update-boundary checkpoint")
    parser.add_argument("--fork-stage", choices=["curve"], help="manual stage to enter at the fork boundary")
    parser.add_argument("--initial-policy")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episode-length", type=int, default=200000)
    parser.add_argument("--episodes-per-update", type=int, default=10)
    parser.add_argument("--action-std-initial", type=float, default=0.2)
    parser.add_argument("--action-std-after-switch", type=float, default=0.1)
    parser.add_argument("--action-std-switch-timestep", type=int, default=1000000)
    parser.add_argument("--route-laps", type=int, default=3)
    parser.add_argument("--progress-reward-scale", type=float, default=0.0)
    parser.add_argument("--checkpoint-frequency", type=int, default=100)
    parser.add_argument("--terminal-penalty", type=float, default=10.0)
    parser.add_argument("--max-simulation-seconds", type=float, default=900.0)
    parser.add_argument("--route-start-replay-frequency", type=int, default=0)
    parser.add_argument("--initial-curriculum-waypoint", type=int, default=0)
    parser.add_argument("--curriculum-plan", required=True)
    parser.add_argument("--stage-control-file", required=True)
    # Branch A: Curvature-Adaptive KL Regularization
    parser.add_argument("--enable-adaptive-kl", action="store_true")
    parser.add_argument("--beta-kl", type=float, default=0.5)
    parser.add_argument("--lambda-curv", type=float, default=2.0)
    parser.add_argument("--expert-policy-path", type=str, default=None)
    # Branch B: Dual-Stream Arbitration & Safety Guardrail Shielding
    parser.add_argument("--enable-dual-stream", action="store_true")
    parser.add_argument("--arbitration-gain", type=float, default=1.5)
    parser.add_argument("--max-arbitration-alpha", type=float, default=0.8)
    parser.add_argument("--enable-guardrail-clamp", action="store_true")
    args = parser.parse_args()

    if args.episodes_per_update != 10:
        raise ValueError("paper main protocol requires 10 complete episodes per update")
    if args.episode_length <= 0:
        raise ValueError("episode step safety limit must be positive")
    if args.checkpoint_frequency <= 0:
        raise ValueError("checkpoint frequency must be positive")
    if args.terminal_penalty <= 0:
        raise ValueError("terminal penalty must be positive")
    if args.max_simulation_seconds <= 0:
        raise ValueError("maximum simulation seconds must be positive")
    if args.route_start_replay_frequency < 0:
        raise ValueError("route-start replay frequency cannot be negative")
    project_root = os.path.abspath(args.project_root)
    output_dir = os.path.abspath(args.output_dir)
    route_file = os.path.abspath(args.route_file)
    args.stage_control_file = os.path.abspath(args.stage_control_file)
    if not os.path.isfile(args.stage_control_file):
        raise ValueError("manual stage control file is missing")
    if args.fork_from:
        allowed = {os.path.basename(args.stage_control_file), "train.log"}
        existing = set(os.listdir(output_dir)) if os.path.isdir(output_dir) else set()
        if existing - allowed:
            raise ValueError("fork output directory must be new and contain only stage control")
        log_path = os.path.join(output_dir, "train.log")
        if os.path.isfile(log_path) and os.path.getsize(log_path) != 0:
            raise ValueError("fork output training log must be empty before launch")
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
        max_simulation_seconds=args.max_simulation_seconds,
        enable_dual_stream=getattr(args, "enable_dual_stream", False),
        arbitration_gain=getattr(args, "arbitration_gain", 1.5),
        max_arbitration_alpha=getattr(args, "max_arbitration_alpha", 0.8),
        enable_guardrail_clamp=getattr(args, "enable_guardrail_clamp", False),
    )
    if getattr(args, "initial_curriculum_waypoint", 0) > 0:
        env.checkpoint_waypoint_index = int(args.initial_curriculum_waypoint)
        env.fresh_start = False
    encoder = EncodeState(LATENT_DIM)
    agent = PPOAgent(
        args.town,
        action_std_init=args.action_std_initial,
        enable_adaptive_kl=getattr(args, "enable_adaptive_kl", False),
        beta_kl=getattr(args, "beta_kl", 0.5),
        lambda_curv=getattr(args, "lambda_curv", 2.0),
    )
    timestep = 0
    episode = 0
    updates = 0
    action_std = args.action_std_initial
    scores = []
    episode_metrics = []
    route_hash = sha256(route_file)
    args.curriculum_plan_sha256 = sha256(args.curriculum_plan)
    curriculum_plan = load_curriculum_plan(
        args.curriculum_plan,
        route_hash,
        len(env._load_paper_route()),
    )
    last_milestone_bucket = 0
    stage_state = {
        "current_stage": "straight",
        "episode_counts": {"straight": 0, "curve": 0, "full": 0},
        "events": [{"stage": "straight", "episode": 0, "timestep": 0}],
    }

    if sum(bool(x) for x in (args.initial_policy, args.resume, args.fork_from)) > 1:
        raise ValueError("use exactly one of --initial-policy, --resume, or --fork-from")
    if bool(args.fork_from) != bool(args.fork_stage):
        raise ValueError("--fork-from and --fork-stage must be used together")
    fork_lineage = None
    selection_start_episode = 0
    if args.initial_policy:
        initial = torch.load(args.initial_policy, map_location="cpu")
        if isinstance(initial, dict) and "policy_state_dict" in initial:
            policy_state = initial["policy_state_dict"]
            old_policy_state = initial.get("old_policy_state_dict", policy_state)
        else:
            policy_state = initial
            old_policy_state = initial
        agent.policy.load_state_dict(policy_state, strict=True)
        agent.old_policy.load_state_dict(old_policy_state, strict=True)
    if args.resume or args.fork_from:
        source_path = args.fork_from or args.resume
        resume = torch.load(source_path, map_location="cpu")
        validate_checkpoint_contract(resume, source_fork=bool(args.fork_from))
        validate_resume_arguments(
            resume.get("arguments", {}), args,
            allow_plan_fork=bool(args.fork_from),
        )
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
        stage_state = resume["manual_curriculum"]
        if args.fork_from:
            if stage_state["current_stage"] != "straight":
                raise ValueError("curve fork requires a straight-stage source")
            if args.fork_stage != "curve":
                raise ValueError("curve fork must enter the curve stage")
            if read_requested_stage(args.stage_control_file) != "curve":
                raise ValueError("curve fork stage-control file must request curve")
            if resume["curriculum_plan_sha256"] != args.curriculum_plan_sha256:
                raise ValueError("curve fork must keep the same curriculum plan")
            selection_start_episode = episode
            fork_lineage = {
                "parent_checkpoint": os.path.abspath(source_path),
                "parent_checkpoint_sha256": sha256(source_path),
                "parent_curriculum_plan_sha256": resume["curriculum_plan_sha256"],
                "parent_fork_lineage": resume.get("fork_lineage"),
                "fork_episode": episode,
                "fork_timestep": timestep,
                "fork_updates": updates,
                "stage_transition": "straight_to_curve_at_fork_boundary",
                "mode": "full_policy_optimizer_rng_curriculum_state",
            }
            stage_state = {
                "current_stage": "curve",
                "episode_counts": dict(stage_state["episode_counts"]),
                "events": list(stage_state["events"]) + [{
                    "stage": "curve",
                    "episode": episode,
                    "timestep": timestep,
                    "event": "manual_curve_stage_fork",
                }],
            }
        else:
            fork_lineage = resume.get("fork_lineage")
            selection_start_episode = int(resume.get("selection_start_episode", 0))
        if sum(stage_state["episode_counts"].values()) != episode:
            raise ValueError("manual stage episode counts differ from checkpoint episode")
        if any(len(resume["buffer"][name]) for name in resume["buffer"]):
            raise ValueError("only empty-buffer update-boundary checkpoints are accepted")
        agent.set_action_std(action_std)
        restore_environment_state(env, resume["environment"])
        restore_rng(resume["rng"])
    elif read_requested_stage(args.stage_control_file) != "straight":
        raise ValueError("a fresh manual-curriculum run must begin in straight stage")

    if getattr(args, "enable_adaptive_kl", False):
        if getattr(args, "expert_policy_path", None):
            print("Loading expert reference policy from {}...".format(args.expert_policy_path), flush=True)
            expert_obj = torch.load(args.expert_policy_path, map_location="cpu")
            agent.set_reference_policy(expert_obj)
        elif args.resume:
            print("Setting reference policy anchor from resumed checkpoint...", flush=True)
            resume_ck = torch.load(args.resume, map_location="cpu")
            agent.set_reference_policy(resume_ck)
        elif args.initial_policy:
            print("Setting reference policy anchor from initial policy...", flush=True)
            init_ck = torch.load(args.initial_policy, map_location="cpu")
            agent.set_reference_policy(init_ck)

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
        "curriculum_plan_sha256": args.curriculum_plan_sha256,
        "trainer_sha256": sha256(__file__),
        "fork_lineage": fork_lineage,
        "selection_start_episode": selection_start_episode,
        "stage_control_protocol": "manual_file_read_only_at_ppo_update_boundary",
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
    best_quality = best_checkpoint_quality(
        episode_metrics[selection_start_episode:], args.episodes_per_update
    )

    consecutive_transition_failures = 0
    try:
        while True:
            if episode % args.episodes_per_update == 0:
                requested_stage = read_requested_stage(args.stage_control_file)
                current_stage = stage_state["current_stage"]
                if validate_next_stage(
                    curriculum_plan["stage_order"], current_stage, requested_stage
                ):
                    stage_state["current_stage"] = requested_stage
                    stage_state["events"].append({
                        "stage": requested_stage,
                        "episode": episode,
                        "timestep": timestep,
                    })
                    print(
                        "MANUAL_CURRICULUM_STAGE_CHANGED stage={} episode={} timestep={}".format(
                            requested_stage, episode, timestep
                        ),
                        flush=True,
                    )
            phase = stage_state["current_stage"]
            segment = select_curriculum_segment(
                curriculum_plan, phase, stage_state["episode_counts"][phase]
            )
            segment_start = int(segment["start"])
            segment_end = segment.get("end")
            force_route_start = segment_start == 0
            route_start_replay = force_route_start and segment_end is None
            env.checkpoint_waypoint_index = segment_start
            env.fresh_start = force_route_start
            observation = env.reset(force_route_start=force_route_start)
            if observation is None:
                for retry_i in range(3):
                    print("WARNING: env.reset() returned None, retrying ({}/3)...".format(retry_i + 1), flush=True)
                    time.sleep(1.0)
                    cleanup_environment(env)
                    observation = env.reset(force_route_start=force_route_start)
                    if observation is not None:
                        break
                if observation is None:
                    raise RuntimeError("environment reset repeatedly returned None")
            # This run selects the episode start explicitly; the environment's
            # ordinary moving checkpoint must not override the next selection.
            env._curriculum_update_enabled = False
            observation = encoder.process(observation)
            current_reward = 0.0
            started = time.time()
            done = False
            info = [0.0, 0.0]
            last_reward = 0.0
            steps = 0
            transition_failed = False
            segment_completed = False
            buffer_start = {
                name: len(getattr(agent.memory, name))
                for name in (
                    "observation", "actions", "log_probs", "rewards", "dones",
                    "risk_severity",
                )
            }
            for _ in range(args.episode_length):
                action = agent.get_action(
                    observation, train=True, risk_severity=scene_risk(env)
                )
                transition = env.step(action)
                if transition is None:
                    transition_failed = True
                    # The control was applied, but no valid physical transition
                    # was observed. Count the interaction, never invent reward.
                    timestep += 1
                    steps += 1
                    break
                next_observation, reward, done, info = transition
                if next_observation is None:
                    transition_failed = True
                    timestep += 1
                    steps += 1
                    break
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
                if segment_end is not None and env.current_waypoint_index >= int(segment_end):
                    segment_completed = True
                    done = True
                    agent.memory.dones[-1] = True
                    info = [
                        float(env.current_waypoint_index - env.episode_start_waypoint_index),
                        float(env.center_lane_deviation / max(env.timesteps, 1)),
                    ]
                    break
                observation = encoder.process(next_observation)

            if transition_failed:
                for name, start in buffer_start.items():
                    del getattr(agent.memory, name)[start:]
                cleanup_environment(env)
                consecutive_transition_failures += 1
                print(
                    "TRAIN_EPISODE_DISCARDED episode={} timestep={} attempted_steps={} "
                    "reason=environment_transition_failure consecutive_failures={}".format(
                        episode + 1, timestep, steps, consecutive_transition_failures
                    ),
                    flush=True,
                )
                if consecutive_transition_failures >= 3:
                    raise RuntimeError("three consecutive environment transition failures")
                continue

            consecutive_transition_failures = 0
            if not done:
                agent.memory.dones[-1] = True

            episode += 1
            stage_state["episode_counts"][phase] += 1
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
                    "curriculum_segment_complete"
                    if segment_completed
                    else (infer_reason(env, last_reward, route_target)
                          if done else "episode_step_safety_limit")
                ),
                "curriculum_phase": phase,
                "curriculum_segment_name": segment["name"],
                "curriculum_segment_end": segment_end,
                "wall_seconds": wall_seconds,
                "simulation_seconds": float(env.episode_simulation_seconds),
                "control_frequency_hz": steps / wall_seconds if wall_seconds else 0.0,
                "action_std": action_std,
                "route_start_replay": bool(route_start_replay),
                "episode_start_waypoint_index": int(
                    env.episode_start_waypoint_index
                ),
            }
            episode_metrics.append(record)
            atomic_json_write(episode_metrics, metrics_path)
            print(
                "TRAIN_EPISODE town={} episode={} timestep={} reward={:.3f} "
                "completion={:.4f} reason={} start_waypoint={} replay={}".format(
                    args.town,
                    episode,
                    timestep,
                    current_reward,
                    record["route_completion"],
                    record["termination_reason"],
                    record["episode_start_waypoint_index"],
                    record["route_start_replay"],
                ),
                flush=True,
            )

            if episode % args.episodes_per_update == 0:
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
                    episode_metrics[selection_start_episode:], args.episodes_per_update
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
                    stage_state,
                    fork_lineage,
                    selection_start_episode,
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
