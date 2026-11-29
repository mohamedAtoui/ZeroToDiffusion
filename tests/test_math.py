import pytest
import torch

from zerotodiffusion.ddpm import Diffusion, NoisePredictor
from zerotodiffusion.vae import VAE, vae_loss


def test_gaussian_kl_has_correct_closed_form_and_weight():
    image = torch.full((2, 784), 0.5)
    mu = torch.tensor([[0.0, 1.0], [2.0, 0.0]])
    logvar = torch.zeros_like(mu)
    total, reconstruction, kl = vae_loss(image, image, mu, logvar, 0.25)
    assert kl.item() == pytest.approx(2.5)
    assert total.item() == pytest.approx(reconstruction.item() + 0.25 * kl.item())
    assert vae_loss(image, image, torch.zeros_like(mu), logvar)[2].item() == 0


def test_reparameterisation_preserves_distribution_and_gradient():
    torch.manual_seed(0)
    mu = torch.full((20000, 1), 2.0, requires_grad=True)
    logvar = torch.full_like(mu, torch.log(torch.tensor(9.0)))
    sample = VAE(1).reparameterize(mu, logvar)
    assert sample.mean().item() == pytest.approx(2, abs=0.1)
    assert sample.var().item() == pytest.approx(9, abs=0.3)
    sample.sum().backward()
    assert torch.equal(mu.grad, torch.ones_like(mu))


def test_forward_noise_matches_closed_form_and_terminal_schedule():
    schedule = Diffusion()
    clean, noise = torch.ones(2, 1, 4, 4), torch.zeros(2, 1, 4, 4)
    timestep = torch.tensor([0, 99])
    actual = schedule.q_sample(clean, timestep, noise)
    assert torch.allclose(actual[:, 0, 0, 0], schedule.alpha_bar[timestep].sqrt())
    assert schedule.alpha_bar[-1] < 0.001
    assert torch.all(schedule.posterior_variance >= 0)


class ZeroNoise(torch.nn.Module):
    def forward(self, image, time):
        return torch.zeros_like(image)


def test_last_reverse_step_adds_no_noise():
    schedule = Diffusion()
    image = torch.ones(1, 1, 4, 4)
    time = torch.zeros(1, dtype=torch.long)
    one = schedule.reverse_step(ZeroNoise(), image, time, torch.ones_like(image))
    other = schedule.reverse_step(ZeroNoise(), image, time, torch.zeros_like(image))
    assert torch.equal(one, other)
    assert torch.allclose(one, image / schedule.alpha[0].sqrt())


def test_unet_backward_and_seeded_sampling():
    torch.set_num_threads(1)
    model = NoisePredictor(channels=4)
    schedule = Diffusion(steps=3)
    output = model(torch.randn(2, 1, 28, 28), torch.tensor([0, 2]))
    assert output.shape == (2, 1, 28, 28)
    output.square().mean().backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )
    first = schedule.sample(model, count=2, generator=torch.Generator().manual_seed(1))
    second = schedule.sample(model, count=2, generator=torch.Generator().manual_seed(1))
    assert torch.equal(first, second)
    assert 0 <= first.min() <= first.max() <= 1
