#!/usr/bin/env python3
"""Audit a strong PPO checkpoint without loading CARLA."""

import argparse
import hashlib
import json

import torch


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_audit(value):
    tensors = []

    def visit(item):
        if torch.is_tensor(item):
            tensors.append(item)
        elif isinstance(item, dict):
            for nested in item.values():
                visit(nested)
        elif isinstance(item, (list, tuple)):
            for nested in item:
                visit(nested)

    visit(value)
    return {
        "tensor_count": len(tensors),
        "all_finite": all(torch.isfinite(tensor).all().item() for tensor in tensors),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    buffer_sizes = {
        name: len(values) for name, values in checkpoint.get("buffer", {}).items()
    }
    core_audit = tensor_audit(
        {
            "policy": checkpoint.get("policy_state_dict", {}),
            "old_policy": checkpoint.get("old_policy_state_dict", {}),
            "optimizer": checkpoint.get("optimizer_state_dict", {}),
        }
    )
    full_audit = tensor_audit(checkpoint)
    result = {
        "path": args.checkpoint,
        "sha256": sha256(args.checkpoint),
        "format": checkpoint.get("format"),
        "episode": checkpoint.get("episode"),
        "timestep": checkpoint.get("timestep"),
        "updates": checkpoint.get("updates"),
        "action_std": checkpoint.get("action_std"),
        "buffer_sizes": buffer_sizes,
        "buffer_empty": not any(buffer_sizes.values()),
        "environment": checkpoint.get("environment"),
        "route_sha256": checkpoint.get("route_sha256"),
        "arguments": checkpoint.get("arguments"),
        "core_tensor_count": core_audit["tensor_count"],
        "full_tensor_count": full_audit["tensor_count"],
        "all_tensors_finite": full_audit["all_finite"],
        "has_rng": bool(checkpoint.get("rng")),
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["buffer_empty"] or not result["all_tensors_finite"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
