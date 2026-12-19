#!/usr/bin/env python3
"""Train a 100D BC actor from audited CARLA BehaviorAgent-guided episodes."""

import argparse
import hashlib
import json
import os
import random
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_split(data_dir, manifest, split):
    observations, actions = [], []
    records, filtered_brake = [], 0
    for record in manifest["episodes"]:
        if record["split"] != split:
            continue
        path = os.path.join(data_dir, record["file"])
        if sha256(path) != record["sha256"]:
            raise ValueError("expert file hash mismatch: {}".format(path))
        with np.load(path) as data:
            obs = data["observations"]
            acts = data["actions"]
            before = data["frame_before"]
            after = data["frame_after"]
            brake = data["expert_brake"]
            n = len(acts)
            if obs.shape != (n, 100) or acts.shape != (n, 2):
                raise ValueError("BC observation/action shape mismatch: {}".format(path))
            if n != record["valid_steps"] or np.any(after <= before):
                raise ValueError("invalid post-action frame audit: {}".format(path))
            if not np.isfinite(obs).all() or not np.isfinite(acts).all():
                raise ValueError("non-finite BC sample: {}".format(path))
            keep = brake <= 0.05
            filtered_brake += int((~keep).sum())
            observations.append(obs[keep].astype(np.float32))
            actions.append(acts[keep].astype(np.float32))
        records.append(record["file"])
    if not records or not any(len(item) for item in actions):
        raise ValueError("no usable {} expert samples".format(split))
    return np.concatenate(observations), np.concatenate(actions), records, filtered_brake


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=10)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        raise ValueError("invalid BC training hyperparameters")
    project_root = os.path.abspath(args.project_root)
    data_dir = os.path.abspath(args.data_dir)
    output_dir = os.path.abspath(args.output_dir)
    os.chdir(project_root)
    sys.path.insert(0, project_root)
    from networks.on_policy.ppo.ppo import ActorCritic

    manifest_path = os.path.join(data_dir, "manifest.json")
    with open(manifest_path, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("format") != "carla-behavioragent-guided-expert-v1":
        raise ValueError("unexpected expert dataset format")
    if len(manifest["episodes"]) != len(manifest["starts"]) * manifest["repeats"]:
        raise ValueError("expert dataset collection incomplete")
    train_x, train_y, train_files, train_brakes = load_split(data_dir, manifest, "train")
    val_x, val_y, val_files, val_brakes = load_split(data_dir, manifest, "validation")
    if set(train_files) & set(val_files):
        raise ValueError("train/validation episode leakage")
    print("BC_DATA train={} val={} filtered_brake={} train_episodes={} val_episodes={}".format(
        len(train_x), len(val_x), train_brakes + val_brakes,
        len(train_files), len(val_files),
    ), flush=True)

    os.makedirs(output_dir, exist_ok=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    # The shared host reports 128 logical CPUs while this container has an
    # 18-core quota. Small BC batches do not benefit from oversubscription.
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ActorCritic(100, 2, action_std_init=0.2).to(device)
    optimizer = torch.optim.Adam(model.actor.parameters(), lr=args.lr)
    train_data = TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y))
    loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_tensor_x = torch.from_numpy(val_x).to(device)
    val_tensor_y = torch.from_numpy(val_y).to(device)
    best_loss, best_epoch, stale = float("inf"), 0, 0
    history = []
    best_path = os.path.join(output_dir, "bc_policy.pt")
    for epoch in range(1, args.epochs + 1):
        model.actor.train()
        total_loss, count = 0.0, 0
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            prediction = model.actor(batch_x)
            loss = torch.mean((prediction - batch_y).pow(2))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(batch_x)
            count += len(batch_x)
        model.actor.eval()
        with torch.no_grad():
            val_loss = float(torch.mean((model.actor(val_tensor_x) - val_tensor_y).pow(2)).item())
        train_loss = total_loss / count
        history.append({"epoch": epoch, "train_mse": train_loss, "validation_mse": val_loss})
        print("BC_EPOCH {} train_mse={:.7f} val_mse={:.7f}".format(epoch, train_loss, val_loss), flush=True)
        if val_loss < best_loss:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            checkpoint = {
                "format": "carla-sim-expert-bc-actorcritic-v1",
                "policy_state_dict": state, "old_policy_state_dict": state,
                "action_std": 0.2, "seed": args.seed,
                "best_epoch": best_epoch, "validation_mse": best_loss,
                "train_samples": len(train_x), "validation_samples": len(val_x),
                "expert_manifest_sha256": sha256(manifest_path),
                "expert_route_sha256": manifest["route_sha256"],
                "expert_vae_sha256": manifest["vae_sha256"],
            }
            temporary = best_path + ".tmp"
            torch.save(checkpoint, temporary)
            os.replace(temporary, best_path)
        else:
            stale += 1
            if stale >= args.patience:
                break
    metrics = {
        "format": "carla-sim-expert-bc-training-v1",
        "best_epoch": best_epoch, "best_validation_mse": best_loss,
        "checkpoint": best_path, "checkpoint_sha256": sha256(best_path),
        "expert_manifest_sha256": sha256(manifest_path),
        "train_files": train_files, "validation_files": val_files,
        "train_samples": len(train_x), "validation_samples": len(val_x),
        "filtered_brake_samples": train_brakes + val_brakes,
        "history": history,
    }
    with open(os.path.join(output_dir, "bc_metrics.json"), "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
        handle.write("\n")
    print("BC_TRAINING_COMPLETE checkpoint={} sha256={} best_val_mse={:.7f}".format(
        best_path, metrics["checkpoint_sha256"], best_loss,
    ), flush=True)


if __name__ == "__main__":
    main()
