import torch
from autoencoder.encoder import VariationalEncoder


def rgb_hwc_to_chw_tensor(image, device):
    tensor = torch.as_tensor(image, dtype=torch.float32, device=device)
    if tensor.ndim != 3 or tensor.shape[-1] != 3:
        raise ValueError(
            "expected RGB HWC image, got shape {}".format(tuple(tensor.shape))
        )
    return tensor.permute(2, 0, 1).unsqueeze(0) / 255.0


class EncodeState():
    def __init__(self, latent_dim):
        self.latent_dim = latent_dim
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        try:
            self.conv_encoder = VariationalEncoder(self.latent_dim).to(self.device)
            self.conv_encoder.load()
            self.conv_encoder.eval()

            for params in self.conv_encoder.parameters():
                params.requires_grad = False
        except Exception as exc:
            raise RuntimeError('Encoder could not be initialized.') from exc
    
    def process(self, observation, deterministic=None):
        image_obs = rgb_hwc_to_chw_tensor(observation[0], self.device)
        if deterministic is not None:
            image_obs = self.conv_encoder(image_obs, deterministic=deterministic)
        else:
            image_obs = self.conv_encoder(image_obs)
        navigation_obs = torch.tensor(observation[1], dtype=torch.float).to(self.device)
        observation = torch.cat((image_obs.view(-1), navigation_obs), -1)
        
        return observation
