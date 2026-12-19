import json
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from simulation.connection import ClientConnection, carla
from simulation.environment import CarlaEnvironment
from simulation.sensors import CameraSensor
from encoder_init import EncodeState
from networks.on_policy.ppo.ppo import ActorCritic
from parameters import LATENT_DIM

def run_g4_smoke():
    print("=== STARTING GATE G4 MODERN END-TO-END SMOKE ===")
    start_time = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 1. Connection & Town07
    print("1. Connecting to CARLA on localhost:2000...")
    client = carla.Client("localhost", 2000)
    client.set_timeout(30.0)
    world = client.get_world()
    current_map = world.get_map().name
    print(f"Current CARLA map: {current_map}")
    if "Town07" not in current_map:
        print("Loading Town07...")
        world = client.load_world("Town07")
        time.sleep(3.0)
        print("Town07 loaded successfully.")

    # 2. Environment setup
    os.environ["CARLA_PAPER_PROTOCOL"] = "1"
    os.environ["CARLA_ROUTE_FILE"] = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "reproduction", "routes", "route-cycles.json"
    )
    os.environ["CARLA_NUMBER_OF_VEHICLES"] = "0"
    os.environ["CARLA_NUMBER_OF_PEDESTRIANS"] = "0"
    os.environ["CARLA_VISUAL_DISPLAY"] = "0"

    print("2. Initializing CarlaEnvironment...")
    env = CarlaEnvironment(
        client, world, "Town07",
        checkpoint_frequency=100,
        progress_reward_scale=5.0,
        terminal_penalty=10.0,
        max_simulation_seconds=30.0,
    )

    # 3. Reset & Observation check
    print("3. Executing env.reset()...")
    obs = env.reset(force_route_start=True)
    assert obs is not None, "env.reset() returned None"
    img, nav = obs
    print(f"Raw image shape: {img.shape}, dtype: {img.dtype}")
    print(f"Navigation state: {nav}, shape: {nav.shape}")
    assert img.shape == (80, 160, 3), f"Expected (80, 160, 3), got {img.shape}"
    assert len(nav) == 5, f"Expected 5D navigation state, got {len(nav)}"

    # 4. VAE Encoder check
    print("4. Testing VAE encoding...")
    encoder = EncodeState(LATENT_DIM)
    state = encoder.process(obs)
    print(f"Full policy observation shape: {state.shape}")
    assert state.shape == (100,), f"Expected 100D state, got {state.shape}"
    assert torch.isfinite(state).all().item(), "State contains non-finite values"

    # 5. PPO ActorCritic Forward pass
    print("5. Testing PPO forward pass...")
    ac = ActorCritic(100, 2, action_std_init=0.2).to(device)
    action, logprob = ac.get_action_and_log_prob(state.unsqueeze(0))
    action_np = action.squeeze(0).cpu().numpy()
    print(f"Sampled action: {action_np}, logprob: {logprob.item()}")

    # 6. Step Action & Post-action Frame Timing check
    print("6. Executing env.step()...")
    prev_frame = env.image_frame
    next_obs, reward, done, info = env.step(action_np)
    curr_frame = env.image_frame
    print(f"Step transition: reward={reward:.4f}, done={done}, info={info}")
    print(f"Camera frames: prev={prev_frame}, curr={curr_frame}, advanced={curr_frame > prev_frame}")
    assert curr_frame > prev_frame, "Post-action frame did not advance!"

    # 7. Checkpoint save & load smoke
    print("7. Testing checkpoint serialization...")
    smoke_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "smoke_runs")
    os.makedirs(smoke_dir, exist_ok=True)
    ckpt_path = os.path.join(smoke_dir, "smoke_checkpoint.pt")
    torch.save({
        "policy": ac.state_dict(),
        "step": 1,
        "finite": True
    }, ckpt_path)
    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert loaded["step"] == 1, "Checkpoint reload mismatch"
    print("Checkpoint save/load verified.")

    # 8. Cleanup actors
    print("8. Cleaning up environment actors...")
    if hasattr(env, "actor_list"):
        client.apply_batch([carla.command.DestroyActor(x) for x in env.actor_list])
    if hasattr(env, "sensor_list"):
        client.apply_batch([carla.command.DestroyActor(x) for x in env.sensor_list])
    time.sleep(0.5)

    duration = time.time() - start_time
    manifest = {
        "gate": "G4",
        "status": "PASSED",
        "carla_version": client.get_server_version(),
        "map": "Town07",
        "obs_shape": list(state.shape),
        "frame_advanced": bool(curr_frame > prev_frame),
        "post_action_verified": True,
        "checkpoint_io_verified": True,
        "duration_seconds": round(duration, 2),
        "device": str(device)
    }
    manifest_path = os.path.join(smoke_dir, "smoke_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved {manifest_path}")
    print("=== GATE G4 SMOKE COMPLETED SUCCESSFULLY ===")

if __name__ == "__main__":
    run_g4_smoke()
