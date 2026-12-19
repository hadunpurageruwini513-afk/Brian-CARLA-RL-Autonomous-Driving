import argparse
import glob
import os

import numpy as np
import torch
from PIL import Image

from autoencoder.encoder import VariationalEncoder
from networks.on_policy.ppo.ppo import ActorCritic
from parameters import LATENT_DIM


def encode_parameters(model, tensor):
    value = model.encoder_layer1(tensor)
    value = model.encoder_layer2(value)
    value = model.encoder_layer3(value)
    value = model.encoder_layer4(value)
    value = torch.flatten(value, start_dim=1)
    value = model.linear(value)
    return model.mu(value), torch.exp(model.sigma(value))


def percentile(values, q):
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("image_glob")
    parser.add_argument("--images", type=int, default=20)
    parser.add_argument("--samples", type=int, default=64)
    args = parser.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = VariationalEncoder(LATENT_DIM).to(device)
    encoder.load()
    encoder.eval()

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    policy = ActorCritic(100, 2, float(checkpoint["action_std"]))
    policy.load_state_dict(checkpoint["policy_state_dict"])
    policy.eval()

    image_paths = sorted(glob.glob(args.image_glob))[:args.images]
    if not image_paths:
        raise RuntimeError("no images matched {}".format(args.image_glob))
    navigation = torch.tensor([0.5, 1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    all_sigmas = []
    within_action_stds = []
    within_action_ranges = []
    deterministic_actions = []
    latent_pair_distances = []

    with torch.no_grad():
        for path in image_paths:
            image = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
            tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(device) / 255.0
            mu, sigma = encode_parameters(encoder, tensor)
            all_sigmas.extend(sigma.flatten().cpu().numpy().tolist())

            deterministic_state = torch.cat((mu.flatten().cpu(), navigation), dim=0)
            deterministic_actions.append(
                policy.actor(deterministic_state).cpu().numpy()
            )
            sampled_actions = []
            sampled_latents = []
            for _ in range(args.samples):
                latent = mu + sigma * torch.randn_like(sigma)
                sampled_latents.append(latent.flatten().cpu().numpy())
                state = torch.cat((latent.flatten().cpu(), navigation), dim=0)
                sampled_actions.append(policy.actor(state).cpu().numpy())
            sampled_actions = np.asarray(sampled_actions)
            sampled_latents = np.asarray(sampled_latents)
            within_action_stds.append(sampled_actions.std(axis=0))
            within_action_ranges.append(
                np.percentile(sampled_actions, 95, axis=0)
                - np.percentile(sampled_actions, 5, axis=0)
            )
            latent_pair_distances.extend(
                np.linalg.norm(sampled_latents[1:] - sampled_latents[:-1], axis=1)
            )

    deterministic_actions = np.asarray(deterministic_actions)
    within_action_stds = np.asarray(within_action_stds)
    within_action_ranges = np.asarray(within_action_ranges)
    print("device={}".format(device))
    print("images={} samples_per_image={}".format(len(image_paths), args.samples))
    print("image_shape={}".format(tuple(image.shape)))
    print(
        "encoder_sigma mean={:.4f} median={:.4f} p90={:.4f} max={:.4f}".format(
            float(np.mean(all_sigmas)),
            percentile(all_sigmas, 50),
            percentile(all_sigmas, 90),
            float(np.max(all_sigmas)),
        )
    )
    print(
        "same_image_latent_pair_l2 mean={:.4f} median={:.4f} p90={:.4f}".format(
            float(np.mean(latent_pair_distances)),
            percentile(latent_pair_distances, 50),
            percentile(latent_pair_distances, 90),
        )
    )
    print(
        "same_image_actor_mean_std steer={:.4f} throttle_raw={:.4f}".format(
            float(within_action_stds[:, 0].mean()),
            float(within_action_stds[:, 1].mean()),
        )
    )
    print(
        "same_image_actor_p95_p05 steer={:.4f} throttle_raw={:.4f}".format(
            float(within_action_ranges[:, 0].mean()),
            float(within_action_ranges[:, 1].mean()),
        )
    )
    print(
        "between_image_mu_actor_std steer={:.4f} throttle_raw={:.4f}".format(
            float(deterministic_actions[:, 0].std()),
            float(deterministic_actions[:, 1].std()),
        )
    )


if __name__ == "__main__":
    main()
