"""Load a saved experiment checkpoint and sample without downloading MNIST."""

import argparse
from pathlib import Path

import torch
from torchvision.utils import save_image

from zerotodiffusion.ddpm import Diffusion, NoisePredictor
from zerotodiffusion.vae import VAE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("count must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if "latent_dim" in checkpoint:
        model = VAE(checkpoint["latent_dim"])
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        with torch.no_grad():
            images = model.decoder(torch.randn(args.count, model.latent_dim)).view(
                -1, 1, 28, 28
            )
    else:
        model = NoisePredictor(config["ddpm_channels"])
        model.load_state_dict(checkpoint["model_state_dict"])
        diffusion = Diffusion(config["diffusion_steps"], beta_end=config["beta_end"])
        images = diffusion.sample(
            model, count=args.count, generator=torch.Generator().manual_seed(args.seed)
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_image(images, args.out, nrow=4)
    print(args.out)


if __name__ == "__main__":
    main()
