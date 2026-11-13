"""
10_vae_gan.py: a VAE and a GAN trained on the same toy data, and measured.

Data: 8 tight Gaussian clusters ("modes") arranged on a ring. Easy to plot in your head, hard to model well.

    VAE  encoder -> (mu, log sigma^2) -> reparameterized z -> decoder; loss = reconstruction + KL  (the ELBO)
    GAN  generator vs discriminator with the non-saturating loss

Two metrics show the classic trade-off (01-ml-foundations/06-generative-models.md):
    precision = fraction of samples that land close to a real mode     (sharpness / quality)
    coverage  = how many of the 8 modes receive a fair share of samples (diversity / no mode collapse)

Run:  pip install torch numpy
      python 10_vae_gan.py      (about a minute on a laptop CPU)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
N_MODES, RADIUS, STD = 8, 2.0, 0.05
CENTERS = torch.tensor([[RADIUS * math.cos(2 * math.pi * k / N_MODES), RADIUS * math.sin(2 * math.pi * k / N_MODES)]
                        for k in range(N_MODES)])


def sample_data(n: int) -> torch.Tensor:
    idx = torch.randint(N_MODES, (n,))
    return CENTERS[idx] + STD * torch.randn(n, 2)


def evaluate(samples: torch.Tensor) -> tuple[float, int]:
    d = torch.cdist(samples, CENTERS)                     # distance to every mode center
    nearest_dist, nearest = d.min(dim=1)
    close = nearest_dist < 4 * STD                        # within 4 standard deviations of a real mode
    precision = close.float().mean().item()
    counts = torch.bincount(nearest[close], minlength=N_MODES)
    covered = int((counts > 0.25 * len(samples) / N_MODES * precision).sum())   # at least 1/4 of a fair share
    return precision, covered


def mlp(i, o, h=128):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


# ---------------------------------------------------------------------------
# VAE
# ---------------------------------------------------------------------------


class VAE(nn.Module):
    def __init__(self, latent=2):
        super().__init__()
        self.enc, self.dec, self.latent = mlp(2, 2 * latent), mlp(latent, 2), latent

    def forward(self, x):
        mu, logvar = self.enc(x).chunk(2, dim=-1)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)          # reparameterization trick
        return self.dec(z), mu, logvar

    def sample(self, n):
        return self.dec(torch.randn(n, self.latent))


def train_vae(steps=3000, batch=256, sigma_x=0.1):
    vae = VAE()
    opt = torch.optim.Adam(vae.parameters(), lr=1e-3)
    for step in range(steps + 1):
        x = sample_data(batch)
        x_hat, mu, logvar = vae(x)
        recon = ((x - x_hat) ** 2).sum(-1).mean() / (2 * sigma_x ** 2)    # -log p(x|z) for a Gaussian decoder
        kl = 0.5 * (mu ** 2 + logvar.exp() - logvar - 1).sum(-1).mean()   # closed-form KL to N(0, I)
        loss = recon + kl                                                  # negative ELBO (up to a constant)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 1000 == 0:
            print(f"  VAE step {step:5d}  -ELBO {loss.item():8.2f}  (recon {recon.item():7.2f}, KL {kl.item():5.2f})")
    return vae


# ---------------------------------------------------------------------------
# GAN
# ---------------------------------------------------------------------------


def train_gan(steps=3000, batch=256, noise_dim=2):
    G, D = mlp(noise_dim, 2), mlp(2, 1)
    opt_g = torch.optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
    ones, zeros = torch.ones(batch, 1), torch.zeros(batch, 1)
    for step in range(steps + 1):
        # 1) discriminator: real -> 1, fake -> 0
        real, fake = sample_data(batch), G(torch.randn(batch, noise_dim)).detach()
        loss_d = F.binary_cross_entropy_with_logits(D(real), ones) + F.binary_cross_entropy_with_logits(D(fake), zeros)
        opt_d.zero_grad()
        loss_d.backward()
        opt_d.step()
        # 2) generator: non-saturating loss, i.e. maximize log D(G(z)) by labeling fakes as real
        loss_g = F.binary_cross_entropy_with_logits(D(G(torch.randn(batch, noise_dim))), ones)
        opt_g.zero_grad()
        loss_g.backward()
        opt_g.step()
        if step % 1000 == 0:
            with torch.no_grad():
                p, c = evaluate(G(torch.randn(2000, noise_dim)))
            print(f"  GAN step {step:5d}  loss_D {loss_d.item():.3f}  loss_G {loss_g.item():.3f}  "
                  f"precision {p:.0%}  modes covered {c}/{N_MODES}")
    return G, noise_dim


def ascii_plot(samples: torch.Tensor, title: str, size: int = 25) -> None:
    grid = [[" "] * (2 * size) for _ in range(size)]
    for x, y in samples.tolist():
        col, row = int((x + 3) / 6 * (2 * size - 1)), int((3 - y) / 6 * (size - 1))
        if 0 <= row < size and 0 <= col < 2 * size:
            grid[row][col] = "#" if grid[row][col] in "#*" else "*"
    print(f"  {title}")
    for row in grid:
        print("  |" + "".join(row) + "|")


if __name__ == "__main__":
    real_p, real_c = evaluate(sample_data(2000))
    print(f"real data: precision {real_p:.0%}, modes covered {real_c}/{N_MODES}\n")

    print("Training a VAE")
    vae = train_vae()
    with torch.no_grad():
        vae_samples = vae.sample(2000)
    vae_p, vae_c = evaluate(vae_samples)

    print("\nTraining a GAN")
    G, nd = train_gan()
    with torch.no_grad():
        gan_samples = G(torch.randn(2000, nd))
    gan_p, gan_c = evaluate(gan_samples)

    print(f"\n{'model':6} {'precision (sharpness)':>22} {'modes covered (diversity)':>27}")
    print(f"{'real':6} {real_p:>22.0%} {real_c:>24}/{N_MODES}")
    print(f"{'VAE':6} {vae_p:>22.0%} {vae_c:>24}/{N_MODES}")
    print(f"{'GAN':6} {gan_p:>22.0%} {gan_c:>24}/{N_MODES}\n")
    ascii_plot(vae_samples[:600], "VAE samples (expect: all modes, smeared between them)")
    ascii_plot(gan_samples[:600], "GAN samples (expect: tight clusters, possibly missing modes)")
    print("\nTry: more GAN steps, a bigger noise_dim, or sigma_x=0.05 for the VAE, and watch the trade-off move.")
