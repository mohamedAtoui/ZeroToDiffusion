"""DDPM in pixel space: closed-form forward noise and ancestral reverse sampling."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class TimeEmbedding(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        frequencies = torch.exp(
            -math.log(10000) * torch.arange(width // 2) / (width // 2 - 1)
        )
        self.register_buffer("frequencies", frequencies)
        self.project = nn.Sequential(
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width)
        )

    def forward(self, time):
        phase = time.float()[:, None] * self.frequencies[None]
        return self.project(torch.cat((phase.sin(), phase.cos()), dim=-1))


class Block(nn.Module):
    def __init__(self, in_channels, out_channels, time_width):
        super().__init__()
        self.first = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.time = nn.Linear(time_width, out_channels)
        self.second = nn.Sequential(
            nn.GroupNorm(4, out_channels),
            nn.SiLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
        )

    def forward(self, image, time):
        hidden = self.first(image) + self.time(time)[:, :, None, None]
        return self.second(F.silu(hidden))


class NoisePredictor(nn.Module):
    """A small U-Net with one skip connection; predicts noise, not digit labels."""

    def __init__(self, channels=16):
        super().__init__()
        self.time = TimeEmbedding()
        self.down = Block(1, channels, 32)
        self.middle = Block(channels, channels * 2, 32)
        self.up = Block(channels * 3, channels, 32)
        self.out = nn.Conv2d(channels, 1, 1)

    def forward(self, image, time):
        embedding = self.time(time)
        skip = self.down(image, embedding)
        hidden = self.middle(F.avg_pool2d(skip, 2), embedding)
        hidden = F.interpolate(hidden, size=skip.shape[-2:], mode="nearest")
        return self.out(self.up(torch.cat((hidden, skip), dim=1), embedding))


class Diffusion(nn.Module):
    def __init__(self, steps=100, beta_start=1e-4, beta_end=0.15):
        super().__init__()
        if steps < 2 or not 0 < beta_start < beta_end < 1:
            raise ValueError(
                "need at least two steps and 0 < beta_start < beta_end < 1"
            )
        beta = torch.linspace(beta_start, beta_end, steps)
        alpha = 1 - beta
        alpha_bar = alpha.cumprod(0)
        previous = F.pad(alpha_bar[:-1], (1, 0), value=1)
        self.steps = steps
        self.register_buffer("beta", beta)
        self.register_buffer("alpha", alpha)
        self.register_buffer("alpha_bar", alpha_bar)
        self.register_buffer(
            "posterior_variance", beta * (1 - previous) / (1 - alpha_bar)
        )

    @staticmethod
    def extract(values, time):
        return values[time][:, None, None, None]

    def q_sample(self, clean, time, noise):
        """x_t = sqrt(alpha_bar_t) x_0 + sqrt(1-alpha_bar_t) epsilon."""
        alpha_bar = self.extract(self.alpha_bar, time)
        return alpha_bar.sqrt() * clean + (1 - alpha_bar).sqrt() * noise

    def reverse_step(self, model, image, time, noise):
        beta = self.extract(self.beta, time)
        alpha = self.extract(self.alpha, time)
        alpha_bar = self.extract(self.alpha_bar, time)
        mean = (
            image - beta * model(image, time) / (1 - alpha_bar).sqrt()
        ) / alpha.sqrt()
        variance = self.extract(self.posterior_variance, time).clamp_min(0)
        return mean + (time > 0)[:, None, None, None] * variance.sqrt() * noise

    @torch.no_grad()
    def sample(self, model, count=16, generator=None):
        model.eval()
        device = self.beta.device
        image = torch.randn(count, 1, 28, 28, device=device, generator=generator)
        for step in reversed(range(self.steps)):
            time = torch.full((count,), step, device=device, dtype=torch.long)
            noise = torch.randn(image.shape, device=device, generator=generator)
            image = self.reverse_step(model, image, time, noise)
        return ((image.clamp(-1, 1) + 1) / 2).cpu()
