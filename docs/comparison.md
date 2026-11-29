# Matched MNIST smoke experiment

This is a real CPU run: seed 7, 2,048 training images, 256 validation images,
three epochs, batch size 64. Both VAEs use KL weights 0.5, 1, 1. The DDPM uses
100 diffusion steps and a linear beta schedule ending at 0.15, leaving less than
0.001 signal variance at the terminal step. All model/data settings are saved in
the report.

| Model | Last training objective | Last validation objective |
|---|---|---|
| vae-d2 | 195.76 BCE + weighted KL | 184.40 BCE + KL |
| vae-d20 | 200.34 BCE + weighted KL | 189.33 BCE + KL |
| DDPM | 0.1075 noise MSE | 0.0979 noise MSE |

The objectives differ in units, reduction, and meaning. This table is a learning
curve check, not a ranking of generated-image quality. These short runs are not
converged, and neither FID nor human quality judgments were measured. Equal epochs
and data do not make the models equal in parameter count, compute, or objective.

![VAE d2 samples](../results/mnist-smoke/vae-d2-samples.png)
![VAE d20 samples](../results/mnist-smoke/vae-d20-samples.png)
![DDPM samples](../results/mnist-smoke/ddpm-samples.png)

The DDPM smoke samples remain poor; learning to predict noise is not the same as
producing convincing digits after three epochs. Keep this failure visible when
extending the training budget.

## Reproduce

```bash
uv run python -m zerotodiffusion.compare \
  --config configs/mnist-smoke.json --out outputs/new-mnist-smoke
```

The command creates fresh checkpoints, sample grids, reconstruction grids, a
forward-noise grid, and `report.json`. It refuses an existing output directory.
The official MNIST test partition is used as a fixed validation sample, without
hyperparameter selection. A later tuned model comparison needs a separate final
evaluation protocol.

## Checkpoints

The actual checkpoint archive has been prepared for GitHub release
`mnist-smoke-v1`, **not yet uploaded**. Its hash and individual checkpoint hashes
are in `results/mnist-smoke/checkpoints.json`. Publishing a download link must
wait until that exact archive is uploaded and verified. You can reproduce the
checkpoint locally with the command above in the meantime.

After downloading a verified archive, extract it into a new directory and run:

```bash
uv run python -m zerotodiffusion.sample \
  --checkpoint outputs/checkpoints/ddpm.pt --out outputs/reloaded-ddpm.png
```

Only load trusted checkpoints. Sampling uses `torch.load(weights_only=True)` and
does not download data. Saved DDPM and VAE checkpoints were actually reloaded
locally before preparing these artifacts.
