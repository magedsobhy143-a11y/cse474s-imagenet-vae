# GUIDE | Step A: create src/vae_io.py (helpers for parts 2 and 3)
# WHAT: load_vae(run_id) loads a trained VAE; encode_means() gives the
#   latent means + labels of a split; dims_by_activity() sorts latent
#   dimensions from most to least active (for the traversals).
# WHEN: run once, then back up to Drive and upload to GitHub.
"""Helpers for using a trained VAE (latent analysis, classification)."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vae import VAE

CKPT_DIR = "/content/drive/MyDrive/CSE474s - ImageNet VAE/checkpoints"


def load_vae(run_id, ckpt_dir=CKPT_DIR, device=None, freeze=True):
    """Load a trained VAE by run name. Latent size is read from the file.

    device=None : uses the GPU if there is one, else the CPU.
    freeze=True : eval mode, no gradients (probes, analysis).
    freeze=False: weights stay trainable (fine-tuning); you set
                  model.train() yourself.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    path = os.path.join(ckpt_dir, run_id + ".pt")
    state = torch.load(path, map_location=device, weights_only=False)
    latent = state["model"]["encoder.fc_mu.weight"].shape[0]
    model = VAE(latent).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    if freeze:
        for p in model.parameters():
            p.requires_grad_(False)
    return model


@torch.no_grad()
def encode_means(model, data, bs=500):
    """Latent MEANS (not samples) and labels for a GPUData split."""
    model.eval()
    mus, ys = [], []
    for x, y in data.batches(bs):
        mu, _ = model.encoder(x)
        mus.append(mu)
        ys.append(y)
    return torch.cat(mus), torch.cat(ys)


def dims_by_activity(mus, thresh=0.01):
    """Returns (dims sorted from most to least active, variances,
    number of active dims)."""
    var = mus.var(dim=0)
    order = torch.argsort(var, descending=True)
    return order, var, int((var > thresh).sum().item())
