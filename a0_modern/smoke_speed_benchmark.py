import os
import sys
import time
import json
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from simulation.connection import ClientConnection, carla
from simulation.environment import CarlaEnvironment
from encoder_init import EncodeState
from networks.on_policy.ppo.agent import PPOAgent
from parameters import LATENT_DIM

def run_speed_smoke():
    print("=== G6 SMOKE BENCHMARK: MEASURING ACTUAL STEP RATE & RESOURCE DEMAND ===", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch Device: {device}", flush=True)

    os.environ["CARLA_PAPER_PROTOCOL"] = "1"
    os.environ["CARLA_ROUTE_FILE"] = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "reproduction", "routes", "route-cycles.json"
    )
    os.environ["CARLA_NUMBER_OF_VEHICLES"] = "0"
    os.environ["CARLA_NUMBER_OF_PEDESTRIANS"] = "0"
    os.environ["CARLA_VISUAL_DISPLAY"] = "0"

    client, world = ClientConnection("Town07").setup()
    env = CarlaEnvironment(
        client, world, "Town07",
        checkpoint_frequency=100,
        progress_reward_scale=5.0,
        terminal_penalty=10.0,
        max_simulation_seconds=30.0,
    )
    encoder = EncodeState(LATENT_DIM)
    agent = PPOAgent("Town07", action_std_init=0.2)

    smoke_output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "smoke_runs", "speed_benchmark")
    os.makedirs(smoke_output_dir, exist_ok=True)

    episodes_target = 10
    max_steps_per_episode = 60

    print(f"Collecting {episodes_target} episodes for 1 complete PPO update benchmark...", flush=True)
    rollout_start = time.time()
    total_steps = 0
    ep_lengths = []

    for ep in range(1, episodes_target + 1):
        obs = env.reset(force_route_start=(ep == 1))
        obs_tensor = encoder.process(obs)
        ep_reward = 0.0
        step_count = 0

        for step in range(max_steps_per_episode):
            action = agent.get_action(obs_tensor, train=True)
            transition = env.step(action)
            next_obs, reward, done, info = transition
            agent.memory.rewards.append(reward)
            agent.memory.dones.append(done)
            ep_reward += reward
            total_steps += 1
            step_count += 1
            if done:
                break
            obs_tensor = encoder.process(next_obs)

        if not done:
            agent.memory.dones[-1] = True

        ep_lengths.append(step_count)
        print(f"  [Smoke Ep {ep:02d}/{episodes_target}] steps={step_count}, reward={ep_reward:.2f}", flush=True)

    rollout_duration = time.time() - rollout_start
    rollout_fps = total_steps / rollout_duration if rollout_duration > 0 else 0.0
    print(f"Rollout finished: {total_steps} steps in {rollout_duration:.2f}s -> Rollout FPS: {rollout_fps:.2f} steps/s", flush=True)

    learn_start = time.time()
    agent.learn()
    learn_duration = time.time() - learn_start
    print(f"PPO Learn (7 epochs) finished in {learn_duration:.2f}s", flush=True)

    total_cycle_time = rollout_duration + learn_duration
    net_fps = total_steps / total_cycle_time if total_cycle_time > 0 else 0.0
    print(f"Net End-to-End Throughput: {net_fps:.2f} steps/s (including env + rollout + VAE + PPO update)", flush=True)

    # Save benchmark result
    result = {
        "benchmark_timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "device": str(device),
        "total_benchmark_steps": total_steps,
        "rollout_seconds": rollout_duration,
        "learn_seconds": learn_duration,
        "total_cycle_seconds": total_cycle_time,
        "rollout_fps": rollout_fps,
        "net_steps_per_second": net_fps,
        "episodes": episodes_target,
        "avg_steps_per_episode": float(np.mean(ep_lengths)),
        "budget_steps": 2200000,
        "estimated_training_hours": 2200000.0 / (net_fps * 3600.0) if net_fps > 0 else 0.0,
        "estimated_training_days": (2200000.0 / (net_fps * 3600.0)) / 24.0 if net_fps > 0 else 0.0
    }

    result_path = os.path.join(smoke_output_dir, "benchmark_metrics.json")
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"BENCHMARK_COMPLETE: net_fps={net_fps:.2f} steps/s, est_hours={result['estimated_training_hours']:.2f}h ({result['estimated_training_days']:.2f} days)", flush=True)

    # Cleanup actors
    try:
        if hasattr(env, "actor_list"):
            client.apply_batch([carla.command.DestroyActor(x) for x in env.actor_list])
        if hasattr(env, "sensor_list"):
            client.apply_batch([carla.command.DestroyActor(x) for x in env.sensor_list])
    except Exception as e:
        print(f"Cleanup note: {e}")

if __name__ == "__main__":
    run_speed_smoke()
