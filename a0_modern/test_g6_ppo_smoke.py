import os
import sys
import time
import json
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from simulation.connection import ClientConnection, carla
from simulation.environment import CarlaEnvironment
from encoder_init import EncodeState
from networks.on_policy.ppo.agent import PPOAgent
from parameters import LATENT_DIM

def run_g6_smoke():
    print("=== STARTING GATE G6 MINIMAL PPO UPDATE SMOKE ===")
    start_time = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Set environment variables
    os.environ["CARLA_PAPER_PROTOCOL"] = "1"
    os.environ["CARLA_ROUTE_FILE"] = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "reproduction", "routes", "route-cycles.json"
    )
    os.environ["CARLA_NUMBER_OF_VEHICLES"] = "0"
    os.environ["CARLA_NUMBER_OF_PEDESTRIANS"] = "0"
    os.environ["CARLA_VISUAL_DISPLAY"] = "0"

    client = carla.Client("localhost", 2000)
    client.set_timeout(30.0)
    world = client.get_world()

    env = CarlaEnvironment(
        client, world, "Town07",
        checkpoint_frequency=100,
        progress_reward_scale=5.0,
        terminal_penalty=10.0,
        max_simulation_seconds=30.0,
    )
    encoder = EncodeState(LATENT_DIM)
    agent = PPOAgent("Town07", action_std_init=0.2)

    smoke_output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "smoke_runs", "ppo_update_smoke")
    os.makedirs(smoke_output_dir, exist_ok=True)

    episodes_target = 10
    max_steps_per_episode = 15  # Short bounded rollout to trigger 1 complete update quickly

    print(f"Running {episodes_target} episodes for 1 complete PPO update...")
    total_steps = 0
    for ep in range(1, episodes_target + 1):
        obs = env.reset(force_route_start=(ep == 1))
        obs_tensor = encoder.process(obs)
        ep_reward = 0.0

        for step in range(max_steps_per_episode):
            action = agent.get_action(obs_tensor, train=True)
            transition = env.step(action)
            next_obs, reward, done, info = transition
            agent.memory.rewards.append(reward)
            agent.memory.dones.append(done)
            ep_reward += reward
            total_steps += 1
            if done:
                break
            obs_tensor = encoder.process(next_obs)

        if not done:
            agent.memory.dones[-1] = True

        print(f"  Episode {ep}/{episodes_target}: steps={step+1}, reward={ep_reward:.3f}")

    print("Verifying rollout buffer before update...")
    buf_len = len(agent.memory.rewards)
    assert buf_len > 0, "Buffer is empty before update"
    print(f"Buffer collected {buf_len} transitions.")

    print("Executing agent.learn() (1 PPO update over 7 epochs)...")
    agent.learn()
    print("agent.learn() completed.")

    print("Verifying buffer completely emptied...")
    assert len(agent.memory.observation) == 0, "Observation buffer not cleared"
    assert len(agent.memory.actions) == 0, "Actions buffer not cleared"
    assert len(agent.memory.log_probs) == 0, "Log_probs buffer not cleared"
    assert len(agent.memory.rewards) == 0, "Rewards buffer not cleared"
    assert len(agent.memory.dones) == 0, "Dones buffer not cleared"
    print("Buffer check passed: 100% empty.")

    print("Verifying policy tensors are finite...")
    for name, param in agent.policy.named_parameters():
        assert torch.isfinite(param).all().item(), f"Param {name} has non-finite values!"
    print("All policy parameters finite and healthy.")

    ckpt_path = os.path.join(smoke_output_dir, "smoke_ppo_update.pt")
    torch.save({
        "policy_state_dict": agent.policy.state_dict(),
        "old_policy_state_dict": agent.old_policy.state_dict(),
        "optimizer_state_dict": agent.optimizer.state_dict(),
        "episodes": episodes_target,
        "timesteps": total_steps,
        "action_std": 0.2
    }, ckpt_path)
    print(f"Saved update checkpoint: {ckpt_path}")

    # Reload check
    loaded = torch.load(ckpt_path, map_location="cpu")
    assert loaded["episodes"] == 10
    print("Checkpoint reload verified.")

    # Cleanup actors
    if hasattr(env, "actor_list"):
        client.apply_batch([carla.command.DestroyActor(x) for x in env.actor_list])
    if hasattr(env, "sensor_list"):
        client.apply_batch([carla.command.DestroyActor(x) for x in env.sensor_list])

    duration = time.time() - start_time
    manifest = {
        "gate": "G6",
        "status": "PASSED",
        "episodes_completed": episodes_target,
        "total_timesteps": total_steps,
        "buffer_cleared": True,
        "parameters_finite": True,
        "checkpoint_saved": ckpt_path,
        "duration_seconds": round(duration, 2)
    }
    manifest_path = os.path.join(smoke_output_dir, "ppo_update_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print("=== GATE G6 MINIMAL PPO UPDATE SMOKE PASSED ===")

if __name__ == "__main__":
    run_g6_smoke()
