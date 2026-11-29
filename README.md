# ZeroToDiffusion

Learn generative modelling by implementing a VAE, then a small pixel-space DDPM
on MNIST. The code exposes the losses, forward noise schedule, and reverse
sampling loop directly.

## What is implemented

- A Gaussian VAE with reparameterisation and BCE + KL loss.
- A small time-conditioned U-Net that predicts diffusion noise.
- Closed-form forward noising and ancestral DDPM sampling.
- One comparison command using identical MNIST subsets, epochs, and batch size.
- Numerical tests for KL, reparameterisation, schedules, and reverse sampling.

The VAE latent dimensions use the same KL warm-up. VAE and DDPM losses have
different units and must not be ranked as if they were the same quality metric.

## Run

Use Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked --group dev
uv run pytest
uv run python -m zerotodiffusion.compare \
  --config configs/mnist-smoke.json --out outputs/mnist-smoke
```

The first experiment downloads MNIST. The smoke config trains on 2,048 images
for three epochs on CPU; it checks the complete pipeline, not converged sample
quality. Use a new output directory for every run. The report includes exact
example IDs, data/source hashes, configuration, per-epoch losses, and timings.

```bash
# Recreate samples from a checkpoint, without retraining.
uv run python -m zerotodiffusion.sample \
  --checkpoint outputs/mnist-smoke/ddpm.pt --out outputs/ddpm-samples.png
```

## Measured example

[The CPU smoke report](results/mnist-smoke/report.json) and
[comparison notes](docs/comparison.md) show the small measured run and its limits.
It is an implementation check, not evidence that one model generates better
digits. Checkpoint hashes and distribution instructions are in the notes.

## Download the trained examples

The [v1 release](https://github.com/mohamedAtoui/ZeroToDiffusion/releases/tag/mnist-smoke-v1)
contains the two VAEs, DDPM, and their report. Use a new extraction directory:

```bash
mkdir -p outputs/checkpoints
curl -fL https://github.com/mohamedAtoui/ZeroToDiffusion/releases/download/mnist-smoke-v1/mnist-smoke-v1-checkpoints.tar.gz -o outputs/checkpoints/models.tar.gz
echo '37d4157caa6fa8ed6372d6ade13e767584dee449d409a67eae4376680851299a  outputs/checkpoints/models.tar.gz' | shasum -a 256 -c -
tar -xzf outputs/checkpoints/models.tar.gz -C outputs/checkpoints
uv run python -m zerotodiffusion.sample \
  --checkpoint outputs/checkpoints/ddpm.pt --out outputs/reloaded-ddpm.png
```

![Forward diffusion: clean digits become noise](results/mnist-smoke/forward-noise.png)

The older VAE figures are retained in [VAE history](docs/vae-history.md). Their
2D/20D runs used different durations and annealing; they are not a controlled
latent-dimension comparison.

## Layout

- `zerotodiffusion/` — VAE, DDPM, matched experiment, and checkpoint sampling.
- `configs/` — explicit training settings.
- `tests/` — CPU numerical and gradient checks; no dataset download.
- `01-foundations/` — probability notes and worked notebooks.
- `02-before-diffusion/vae/` — the original VAE visualisation entry point.
- `results/`, `docs/` — measured artifacts and short method notes.

Start with the [probability review](01-foundations/probability-review.md), then
read `vae.py`, `ddpm.py`, and the tests. Conditioning and attention are future
work.

References: [VAE](https://arxiv.org/abs/1312.6114),
[DDPM](https://arxiv.org/abs/2006.11239). Dataset: MNIST, via torchvision.
