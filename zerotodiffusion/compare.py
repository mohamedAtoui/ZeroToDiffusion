"""Train matched-data VAE baselines and a DDPM, exporting raw learning curves."""

import argparse
import hashlib
import json
import platform
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.utils import save_image

from zerotodiffusion.ddpm import Diffusion, NoisePredictor
from zerotodiffusion.vae import VAE, train_epoch, vae_loss


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def loader(dataset, batch_size, seed, shuffle):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed),
    )


@torch.no_grad()
def vae_validation(model, dataset, batch_size, seed):
    model.eval()
    torch.manual_seed(seed)
    sums = np.zeros(3)
    for image, _ in loader(dataset, batch_size, seed, False):
        image = image.flatten(1)
        sums += np.array([loss.item() for loss in vae_loss(*_vae_args(model, image))])
    return dict(zip(("elbo_loss", "bce", "kl"), (sums / len(dataset)).tolist()))


def _vae_args(model, image):
    reconstructed, mu, log_var = model(image)
    return reconstructed, image, mu, log_var


@torch.no_grad()
def noise_validation(model, diffusion, dataset, batch_size, seed):
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    total = 0.0
    for image, _ in loader(dataset, batch_size, seed, False):
        noise = torch.randn(image.shape, generator=generator)
        timestep = torch.randint(diffusion.steps, (len(image),), generator=generator)
        prediction = model(diffusion.q_sample(image * 2 - 1, timestep, noise), timestep)
        total += F.mse_loss(prediction, noise, reduction="sum").item()
    return total / (len(dataset) * 784)


def run(config, out, data_root):
    if out.exists():
        raise FileExistsError(f"refusing to overwrite experiment directory {out}")
    seed_all(config["seed"])
    torch.set_num_threads(config.get("threads", 1))
    train = datasets.MNIST(
        data_root, train=True, download=True, transform=transforms.ToTensor()
    )
    test = datasets.MNIST(
        data_root, train=False, download=True, transform=transforms.ToTensor()
    )
    generator = torch.Generator().manual_seed(config["seed"])
    train_ids = torch.randperm(len(train), generator=generator)[
        : config["train_samples"]
    ].tolist()
    test_ids = torch.randperm(len(test), generator=generator)[
        : config["test_samples"]
    ].tolist()
    train, test = Subset(train, train_ids), Subset(test, test_ids)
    out.mkdir(parents=True)
    provenance = {
        "source_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(__file__).parent.glob("*.py")
        },
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "device": "cpu",
        "mnist_raw_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (data_root / "MNIST/raw").glob("*-ubyte")
        },
    }
    report = {
        "schema_version": 1,
        "config": config,
        "provenance": provenance,
        "train_ids": train_ids,
        "validation_ids": test_ids,
        "models": [],
    }
    # MNIST's official test partition is used only for monitoring/reporting here.
    # There is no hyperparameter search; a future tuned comparison needs a fresh final test.
    for latent_dim in config["latent_dims"]:
        seed_all(config["seed"])
        model = VAE(latent_dim)
        optimizer = torch.optim.Adam(model.parameters(), lr=config["vae_lr"])
        batches = loader(train, config["batch_size"], config["seed"], True)
        rows = []
        start = time.perf_counter()
        for epoch in range(1, config["epochs"] + 1):
            weight = (
                min(1.0, epoch / config["kl_warmup_epochs"])
                if config["kl_warmup_epochs"]
                else 1.0
            )
            metrics = train_epoch(
                model, batches, optimizer, torch.device("cpu"), weight
            )
            rows.append(
                {
                    "epoch": epoch,
                    "kl_weight": weight,
                    "training": metrics,
                    "validation": vae_validation(
                        model, test, config["batch_size"], config["seed"] + 999
                    ),
                }
            )
            print(f"vae-{latent_dim} epoch {epoch}: {metrics['loss']:.3f}", flush=True)
        name = f"vae-d{latent_dim}"
        with torch.no_grad():
            sample = model.decoder(torch.randn(16, latent_dim)).view(-1, 1, 28, 28)
            first = torch.stack([test[i][0] for i in range(16)])
            reconstructed = model.decoder(model.encoder(first.flatten(1))[0]).view(
                -1, 1, 28, 28
            )
        save_image(sample, out / f"{name}-samples.png", nrow=4)
        save_image(
            torch.cat((first, reconstructed)),
            out / f"{name}-reconstructions.png",
            nrow=16,
        )
        checkpoint = out / f"{name}.pt"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "latent_dim": latent_dim,
                "config": config,
                "history": rows,
            },
            checkpoint,
        )
        report["models"].append(
            {
                "name": name,
                "parameters": sum(p.numel() for p in model.parameters()),
                "wall_s": time.perf_counter() - start,
                "history": rows,
                "checkpoint_sha256": hashlib.sha256(
                    checkpoint.read_bytes()
                ).hexdigest(),
            }
        )
    seed_all(config["seed"])
    model = NoisePredictor(config["ddpm_channels"])
    diffusion = Diffusion(config["diffusion_steps"], beta_end=config["beta_end"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["ddpm_lr"])
    rows = []
    batches = loader(train, config["batch_size"], config["seed"], True)
    start = time.perf_counter()
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        total = 0.0
        for image, _ in batches:
            timestep = torch.randint(diffusion.steps, (len(image),))
            noise = torch.randn_like(image)
            prediction = model(
                diffusion.q_sample(image * 2 - 1, timestep, noise), timestep
            )
            loss = F.mse_loss(prediction, noise)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(image)
        rows.append(
            {
                "epoch": epoch,
                "training_noise_mse": total / len(train),
                "validation_noise_mse": noise_validation(
                    model, diffusion, test, config["batch_size"], config["seed"] + 999
                ),
            }
        )
        print(f"ddpm epoch {epoch}: {total / len(train):.4f}", flush=True)
    save_image(
        diffusion.sample(
            model, generator=torch.Generator().manual_seed(config["seed"])
        ),
        out / "ddpm-samples.png",
        nrow=4,
    )
    clean = torch.stack([test[i][0] for i in range(4)]) * 2 - 1
    noise = torch.randn_like(clean)
    noised = [
        diffusion.q_sample(clean, torch.full((4,), t, dtype=torch.long), noise)
        for t in (
            0,
            diffusion.steps // 3,
            2 * diffusion.steps // 3,
            diffusion.steps - 1,
        )
    ]
    save_image((torch.cat(noised) + 1) / 2, out / "forward-noise.png", nrow=4)
    checkpoint = out / "ddpm.pt"
    torch.save(
        {"model_state_dict": model.state_dict(), "config": config, "history": rows},
        checkpoint,
    )
    report["models"].append(
        {
            "name": "ddpm",
            "parameters": sum(p.numel() for p in model.parameters()),
            "wall_s": time.perf_counter() - start,
            "history": rows,
            "terminal_alpha_bar": diffusion.alpha_bar[-1].item(),
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        }
    )
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(out / "report.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/mnist-smoke.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if (
        min(
            config["epochs"],
            config["batch_size"],
            config["train_samples"],
            config["test_samples"],
        )
        < 1
    ):
        parser.error("budgets must be positive")
    if config["test_samples"] < 16:
        parser.error(
            "at least 16 validation images are needed for the visual comparison"
        )
    run(config, args.out, args.data)


if __name__ == "__main__":
    main()
