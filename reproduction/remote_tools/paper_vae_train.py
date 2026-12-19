#!/usr/bin/env python3
"""Reproducible VAE training for the paper-protocol track.

The repository's immutable author models are never overwritten.  This runner
uses the pre-registered 9,600/2,400 split, keeps augmentation only on training,
does not shuffle validation/test, and writes strong best/last checkpoints.
"""

import argparse
import hashlib
import json
import os
import platform
import random
import sys
import time

import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from autoencoder.vae import VariationalAutoencoder


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(4 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def load_split(path):
    with open(path, "r") as handle:
        value = json.load(handle)
    if value["count"] != len(value["indices"]):
        raise ValueError("split count mismatch: {}".format(path))
    return value


def capture_rng(loader_generator):
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "train_loader_generator": loader_generator.get_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state, loader_generator):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    loader_generator.set_state(state["train_loader_generator"])
    if torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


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


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def loss_for_batch(model, inputs):
    reconstruction = model(inputs)
    return ((inputs - reconstruction) ** 2).sum() + model.encoder.kl


def run_epoch(model, loader, optimizer, device, max_batches=None):
    model.train()
    total_loss = 0.0
    examples = 0
    batches = 0
    for inputs, _ in loader:
        if max_batches is not None and batches >= max_batches:
            break
        inputs = inputs.to(device, non_blocking=True)
        loss = loss_for_batch(model, inputs)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item())
        examples += int(inputs.shape[0])
        batches += 1
    if examples == 0:
        raise RuntimeError("training epoch consumed no samples")
    return total_loss / examples, examples, batches


def evaluate(model, loader, device, max_batches=None):
    model.eval()
    total_loss = 0.0
    examples = 0
    batches = 0
    with torch.no_grad():
        for inputs, _ in loader:
            if max_batches is not None and batches >= max_batches:
                break
            inputs = inputs.to(device, non_blocking=True)
            loss = loss_for_batch(model, inputs)
            total_loss += float(loss.item())
            examples += int(inputs.shape[0])
            batches += 1
    if examples == 0:
        raise RuntimeError("evaluation consumed no samples")
    return total_loss / examples, examples, batches


def checkpoint_value(
    model,
    optimizer,
    epoch,
    best_validation_loss,
    loader_generator,
    args,
    train_split,
    validation_split,
    split_hashes,
    metrics,
):
    return {
        "format": "paper-protocol-vae-v1",
        "epoch": epoch,
        "best_validation_loss": best_validation_loss,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "rng": capture_rng(loader_generator),
        "train_indices": train_split["indices"],
        "validation_indices": validation_split["indices"],
        "split_hashes": split_hashes,
        "transforms": {
            "train": ["RandomRotation(30)", "RandomHorizontalFlip()", "ToTensor()"],
            "validation": ["ToTensor()"],
            "repository_test": ["ToTensor()"],
        },
        "shuffle": {"train": True, "validation": False, "repository_test": False},
        "arguments": vars(args),
        "metrics": metrics,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--train-indices", required=True)
    parser.add_argument("--validation-indices", required=True)
    parser.add_argument("--test-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--latent-dim", type=int, default=95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-train-batches", type=int)
    parser.add_argument("--max-validation-batches", type=int)
    parser.add_argument("--skip-final-test", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    best_path = os.path.join(args.output_dir, "vae_best.pt")
    last_path = os.path.join(args.output_dir, "vae_last.pt")
    metrics_path = os.path.join(args.output_dir, "metrics.json")
    compatibility_dir = os.path.join(args.output_dir, "author-compatible")
    os.makedirs(compatibility_dir, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_split = load_split(args.train_indices)
    validation_split = load_split(args.validation_indices)
    if set(train_split["indices"]) & set(validation_split["indices"]):
        raise ValueError("train and validation indices overlap")
    if len(train_split["indices"]) != 9600 or len(validation_split["indices"]) != 2400:
        raise ValueError("paper split must be exactly 9600/2400")

    split_hashes = {
        "train_indices_sha256": sha256(args.train_indices),
        "validation_indices_sha256": sha256(args.validation_indices),
        "test_manifest_sha256": sha256(args.test_manifest),
    }
    train_transform = transforms.Compose(
        [
            transforms.RandomRotation(30),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ]
    )
    evaluation_transform = transforms.Compose([transforms.ToTensor()])
    train_source = datasets.ImageFolder(
        os.path.join(args.dataset_root, "train"), transform=train_transform
    )
    validation_source = datasets.ImageFolder(
        os.path.join(args.dataset_root, "train"), transform=evaluation_transform
    )
    test_source = datasets.ImageFolder(
        os.path.join(args.dataset_root, "test"), transform=evaluation_transform
    )
    if len(train_source) != 12000 or len(validation_source) != 12000:
        raise ValueError("source train dataset must contain 12000 images")
    if len(test_source) != 2000:
        raise ValueError("repository test dataset must contain 2000 images")

    train_data = Subset(train_source, train_split["indices"])
    validation_data = Subset(validation_source, validation_split["indices"])
    loader_generator = torch.Generator()
    loader_generator.manual_seed(args.seed)
    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": torch.cuda.is_available(),
        "worker_init_fn": seed_worker,
    }
    train_loader = DataLoader(
        train_data, shuffle=True, generator=loader_generator, **loader_options
    )
    validation_loader = DataLoader(
        validation_data, shuffle=False, **loader_options
    )
    test_loader = DataLoader(test_source, shuffle=False, **loader_options)

    model = VariationalAutoencoder(latent_dims=args.latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    start_epoch = 1
    best_validation_loss = float("inf")
    metrics = []
    if args.resume:
        resume = torch.load(args.resume, map_location=device)
        if resume.get("format") != "paper-protocol-vae-v1":
            raise ValueError("unsupported resume checkpoint format")
        if resume["split_hashes"] != split_hashes:
            raise ValueError("resume checkpoint split hashes do not match")
        model.load_state_dict(resume["model_state_dict"], strict=True)
        optimizer.load_state_dict(resume["optimizer_state_dict"])
        start_epoch = int(resume["epoch"]) + 1
        best_validation_loss = float(resume["best_validation_loss"])
        metrics = list(resume.get("metrics", []))
        restore_rng(resume["rng"], loader_generator)

    run_manifest = {
        "format": "paper-protocol-vae-run-v1",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "split_hashes": split_hashes,
        "arguments": vars(args),
    }
    atomic_json_write(run_manifest, os.path.join(args.output_dir, "run_manifest.json"))

    for epoch in range(start_epoch, args.epochs + 1):
        started = time.time()
        train_loss, train_examples, train_batches = run_epoch(
            model,
            train_loader,
            optimizer,
            device,
            args.max_train_batches,
        )
        validation_loss, validation_examples, validation_batches = evaluate(
            model,
            validation_loader,
            device,
            args.max_validation_batches,
        )
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "train_examples": train_examples,
            "validation_examples": validation_examples,
            "train_batches": train_batches,
            "validation_batches": validation_batches,
            "wall_seconds": time.time() - started,
        }
        metrics.append(record)
        improved = validation_loss < best_validation_loss
        if improved:
            best_validation_loss = validation_loss
        value = checkpoint_value(
            model,
            optimizer,
            epoch,
            best_validation_loss,
            loader_generator,
            args,
            train_split,
            validation_split,
            split_hashes,
            metrics,
        )
        atomic_torch_save(value, last_path)
        if improved:
            atomic_torch_save(value, best_path)
        atomic_json_write(metrics, metrics_path)
        print(
            "EPOCH {}/{} train={:.6f} validation={:.6f} best={:.6f} wall={:.1f}s".format(
                epoch,
                args.epochs,
                train_loss,
                validation_loss,
                best_validation_loss,
                record["wall_seconds"],
            ),
            flush=True,
        )

    if not args.skip_final_test:
        best = torch.load(best_path, map_location=device)
        model.load_state_dict(best["model_state_dict"], strict=True)
        test_loss, test_examples, test_batches = evaluate(model, test_loader, device)
        test_result = {
            "role": "repository-supplied external test set; not paper validation",
            "loss": test_loss,
            "examples": test_examples,
            "batches": test_batches,
            "checkpoint": "vae_best.pt",
        }
        atomic_json_write(test_result, os.path.join(args.output_dir, "test_metrics.json"))

    best = torch.load(best_path, map_location="cpu")
    model.load_state_dict(best["model_state_dict"], strict=True)
    model = model.cpu()
    atomic_torch_save(
        model.state_dict(),
        os.path.join(compatibility_dir, "var_autoencoder.pth"),
    )
    atomic_torch_save(
        model.encoder.state_dict(),
        os.path.join(compatibility_dir, "var_encoder_model.pth"),
    )
    atomic_torch_save(
        model.decoder.state_dict(),
        os.path.join(compatibility_dir, "var_decoder_model.pth"),
    )
    print("PAPER_VAE_TRAINING_COMPLETE {}".format(args.output_dir), flush=True)


if __name__ == "__main__":
    sys.exit(main())
