# ZeroToDiffusion

From pure noise to deep understanding — working through the math and the code
behind diffusion models, building each prerequisite before moving on.

**Where this is now: the VAE stage is done and running.** Diffusion itself is the
next stage and is not implemented yet — the sections below say exactly what
exists.

## What the VAE produces

A fully-connected VAE on MNIST, trained with a **2-dimensional** latent space so
the whole latent can be drawn. Everything here is output from
`02-before-diffusion/vae/vae_mnist.py`, not borrowed from a paper.

![A 20x20 grid of digits decoded from a regular sweep of the 2D latent space, morphing continuously between digit classes](docs/assets/latent-manifold.png)

That grid is the reason to compress to two dimensions. Each tile is the decoder's
output at one point on a regular sweep of the latent plane, so you can watch
1 → 7 → 9 → 4, and 0 → 6 → 2 → 3 → 8, bleed into each other. The classes are not
labelled anywhere in the loss — the structure is what the model had to invent to
reconstruct digits through a 2-number bottleneck.

| Samples from the prior | Reconstructions |
|---|---|
| ![64 digits decoded from random draws of z ~ N(0, I)](docs/assets/samples.png) | ![Original MNIST digits above their reconstructions](docs/assets/reconstructions.png) |
| Draw `z ~ N(0, I)`, decode. Most are legible digits. | Top row in, bottom row out. |

Reconstructions are blurry, and some digits come back as a different digit — a
4 returns as a 9, a 5 as a 4. That is the 2D bottleneck being honest: two numbers
are not enough to keep both stroke detail and class identity, and BCE
reconstruction loss prefers hedged, averaged strokes over a committed guess.

## What the latent dimension actually buys

The same architecture at `--latent-dim 20`. Same data, batch size and learning
rate; the 2D run had KL annealing on and ran 20 epochs, the 20D run 25 — both
were flat by the end, so the gap below is not a training-length artefact:

| | 2 dimensions | 20 dimensions |
|---|---|---|
| **Reconstruction** | ![blurry, with digits changing identity](docs/assets/reconstructions.png) | ![sharp, identities preserved](docs/assets/reconstructions-d20.png) |
| **Prior samples** | ![soft but consistently digit-like](docs/assets/samples.png) | ![sharper strokes, more malformed shapes](docs/assets/samples-d20.png) |
| Total loss | 140.4 | **98.7** |
| — reconstruction | 133.7 | **78.2** |
| — KL | 6.7 | 20.6 |

Reconstruction improves exactly as you would expect: every digit keeps its class
at 20 dimensions, and the strokes are crisp.

The samples are the interesting half, and they go the *other* way. At 2
dimensions almost every draw from the prior is a plausible digit; at 20, more of
them are broken. Nothing is wrong — a 20-dimensional Gaussian has far more volume
than the encoder's outputs actually occupy, so a random `z` often lands in a
region the decoder was never trained on. The KL term rises from 6.7 to 20.6,
which is that same gap measured directly: the aggregate posterior has drifted
further from the prior it is supposed to match.

That tension — sharp reconstructions versus a latent you can sample from — is the
whole reason the next stage exists. Diffusion attacks it from the other side:
instead of compressing to a latent and hoping the prior matches, it defines a
forward noising process whose endpoint *is* the prior by construction.

![Total loss falling from 179 to 140 over 20 epochs, and the same loss split into its reconstruction and KL terms](docs/assets/loss-curves.png)

Worth noticing in the right-hand panel: the KL term sits near 7 while
reconstruction sits near 134. The bottleneck is doing almost all of the work, and
the prior-matching term is cheap — which is exactly why the latent plane above
comes out smooth and centred rather than scattered.

Reproduce all of it:

```bash
uv run python 02-before-diffusion/vae/vae_mnist.py \
  --latent-dim 2 --epochs 20 --kl-anneal --visualize-latent
```

Writes `outputs/vae/` — the five figures above plus a checkpoint. CPU is fine;
it takes minutes.

## Motivation

Diffusion models power state-of-the-art image generation (Stable Diffusion,
DALL-E, Imagen), but their math can feel opaque. This repo builds understanding
from the ground up: probability fundamentals first, then pre-diffusion baselines,
then diffusion derived and coded from scratch. Every concept gets both a theory
writeup and working code.

## Repo Structure

```
01-foundations/                  Math and the generative-model landscape
  probability-review.md          Gaussians, Bayes, KL divergence, ELBO
  generative-models-landscape.md
  notebooks/gaussian_basics.ipynb
  notebooks/kl_divergence_demo.ipynb
02-before-diffusion/vae/
  README.md                      VAE theory notes
  vae_mnist.py                   the implementation — encoder, decoder,
                                 reparameterisation, BCE + KL with annealing
docs/assets/                     the figures in this README
```

Still to come: diffusion theory and derivation, a DDPM implementation, a
comparison against the VAE baseline, and attention/conditioning. Those
directories will appear when there is code in them.

## Getting Started

### Local Setup (recommended)

This project uses [uv](https://docs.astral.sh/uv/) for dependency management.

```bash
# Install uv if you haven't
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and setup
git clone https://github.com/mohamedAtoui/ZeroToDiffusion.git
cd ZeroToDiffusion
uv sync

# Run the VAE
uv run python 02-before-diffusion/vae/vae_mnist.py

# Run with options
uv run python 02-before-diffusion/vae/vae_mnist.py \
  --latent-dim 2 --epochs 20 --kl-anneal --visualize-latent
```

Writes `outputs/vae/` — the five figures above plus a checkpoint. CPU is fine;
it takes minutes.

### Google Colab

The notebooks in this repo include Colab setup cells. Open any `.ipynb` file in GitHub and click "Open in Colab", or upload directly to [colab.research.google.com](https://colab.research.google.com).

## Progress

- [x] Probability review (Gaussians, Bayes, KL, ELBO)
- [x] Gaussian basics notebook
- [x] KL divergence and ELBO notebook
- [x] Generative models landscape survey
- [x] VAE theory writeup
- [x] VAE implementation on MNIST, with latent-space visualisation
- [ ] Forward/reverse diffusion process and the ELBO for DDPM
- [ ] DDPM implementation (UNet, noise schedule, sampling loop)
- [ ] VAE vs DDPM comparison on the same data
- [ ] Conditioning and attention

## Key Resources

- [Lilian Weng: What are Diffusion Models?](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/)
- [Stanford CS236: Deep Generative Models](https://deepgenerativemodels.github.io/)
- [Calvin Luo: Understanding Diffusion Models (monograph)](https://arxiv.org/abs/2208.11970)
- [Hugging Face Diffusion Models Course](https://huggingface.co/learn/diffusion-course)
- [Auto-Encoding Variational Bayes (Kingma & Welling, 2014)](https://arxiv.org/abs/1312.6114)
- [DDPM (Ho et al., 2020)](https://arxiv.org/abs/2006.11239)

## License

This project is for educational purposes.
