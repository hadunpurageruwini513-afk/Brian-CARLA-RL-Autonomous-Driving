import sys
import os
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from autoencoder.encoder import VariationalEncoder
from autoencoder.decoder import Decoder
from autoencoder.vae import VariationalAutoencoder

def evaluate_vae():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    enc_path = os.path.join(base_dir, "autoencoder", "model", "var_encoder_model.pth")
    vae_path = os.path.join(base_dir, "autoencoder", "model", "var_autoencoder.pth")

    print(f"Loading encoder from: {enc_path}")
    encoder = VariationalEncoder(95).to(device)
    encoder.load_state_dict(torch.load(enc_path, map_location=device))
    encoder.eval()

    # Forward pass on synthetic batch
    x = torch.rand(4, 3, 80, 160, device=device)
    with torch.no_grad():
        z = encoder(x)
    print(f"Encoder output shape: {z.shape}")
    assert z.shape == (4, 95), f"Expected (4, 95), got {z.shape}"
    assert torch.isfinite(z).all().item(), "Latent vector contains non-finite values"
    print(f"Latent mean: {z.mean().item():.4f}, std: {z.std().item():.4f}")

    print(f"Loading autoencoder from: {vae_path}")
    vae = VariationalAutoencoder(95).to(device)
    vae.load_state_dict(torch.load(vae_path, map_location=device))
    vae.eval()

    with torch.no_grad():
        x_hat = vae(x)
    print(f"VAE reconstructed shape: {x_hat.shape}")
    assert x_hat.shape == (4, 3, 80, 160), f"Expected (4, 3, 80, 160), got {x_hat.shape}"
    assert torch.isfinite(x_hat).all().item(), "Reconstruction contains non-finite values"
    mse = torch.nn.functional.mse_loss(x, x_hat).item()
    print(f"Synthetic reconstruction MSE: {mse:.4f}")
    print("G3_VAE_EVALUATION_PASSED")

if __name__ == "__main__":
    evaluate_vae()
