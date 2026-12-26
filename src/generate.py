"""Step 3: generate images with the decoder of a trained VAE or VAE-GAN.

Three ways to draw latent codes:
  prior     z ~ N(0, I)
  gaussian  one Gaussian (full covariance) fitted to all TRAIN latent means
  class     one Gaussian per class with Ledoit-Wolf shrinkage covariance

Why one shrinkage Gaussian per class (and not a mixture): the latent size is
256, so a full covariance has about 33,000 free values, while a class has 1,170
TRAIN images (117 in the 10% setting). A mixture would split that data further.
Ledoit-Wolf keeps the covariance well conditioned even with fewer samples than
dimensions.

Only TRAIN is used for fitting. VAL is used only for reconstruction MSE.
"""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.covariance import LedoitWolf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RunRecord, seed_everything
from data import GPUData
from vae_io import encode_means, load_vae

NUM_CLASSES = 10
CLASS_NAMES = [
    "garter snake", "Boston bull", "miniature schnauzer", "kit fox",
    "snow leopard", "horse cart", "recreational vehicle", "sleeping bag",
    "turnstile", "agaric",
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fit_gaussian(codes, shrink, jitter=1e-6):
    """Returns (mean, L) with covariance = L L^T."""
    x = np.asarray(codes, dtype=np.float64)
    mean = x.mean(axis=0)
    if shrink:
        cov = LedoitWolf().fit(x).covariance_
    else:
        cov = np.cov(x, rowvar=False) + jitter * np.eye(x.shape[1])
    return torch.from_numpy(mean), torch.linalg.cholesky(torch.from_numpy(cov))


def sample_gaussian(mean, chol, n, generator):
    eps = torch.randn(n, len(mean), generator=generator, dtype=torch.float64)
    return (mean + eps @ chol.T).float()


def fit_class_gaussians(codes, labels, indices=None):
    """One Gaussian per class. `indices` restricts the fit to a labelled
    subset of TRAIN (use train_10pct_idx.npy in the 10% setting)."""
    codes, labels = np.asarray(codes), np.asarray(labels)
    if indices is not None:
        codes, labels = codes[indices], labels[indices]
    return [fit_gaussian(codes[labels == c], shrink=True)
            for c in range(NUM_CLASSES)]


def sample_classes(gaussians, n_per_class, seed):
    """Latent codes and intended labels, equal numbers per class."""
    g = torch.Generator().manual_seed(seed)
    z = torch.cat([sample_gaussian(m, L, n_per_class, g) for m, L in gaussians])
    y = torch.arange(len(gaussians)).repeat_interleave(n_per_class)
    return z, y


@torch.no_grad()
def decode(model, z, bs=500):
    """Latent codes -> images (N, 3, 64, 64) in [0, 1], on the CPU."""
    device = next(model.parameters()).device
    model.eval()
    return torch.cat([model.decoder(z[i:i + bs].to(device)).cpu()
                      for i in range(0, len(z), bs)])


def to_uint8_nhwc(images):
    """Same layout as the arrays in t13_subset.npz."""
    return (images.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).numpy()


@torch.no_grad()
def recon_mse(model, data, bs=500):
    """Mean squared error per pixel and channel, decoding the latent mean."""
    model.eval()
    sse, n = 0.0, 0
    for x, _ in data.batches(bs):
        mu, _ = model.encoder(x)
        sse += ((model.decoder(mu) - x) ** 2).sum().item()
        n += x.numel()
    return sse / n


# ---------- figures ----------

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def save_grid(images, path, title, ncols=8, row_labels=None):
    plt = _plt()
    nrows = int(np.ceil(len(images) / ncols))
    fig, axes = plt.subplots(nrows, ncols, squeeze=False,
                             figsize=(ncols + (2 if row_labels else 0),
                                      nrows + 0.6))
    for i, ax in enumerate(axes.flat):
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        if i < len(images):
            ax.imshow(images[i].permute(1, 2, 0).numpy())
    if row_labels:
        for r, name in enumerate(row_labels):
            axes[r][0].set_ylabel(name, rotation=0, ha="right", va="center")
    fig.suptitle(title)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def save_reconstructions(model, val, indices, path, title, ncols=10):
    """Rows alternate: original VAL images, then their reconstructions."""
    x = val.X[indices].float() / 255.0
    with torch.no_grad():
        mu, _ = model.encoder(x)
        xhat = model.decoder(mu)
    rows = []
    for i in range(0, len(indices), ncols):
        rows += [x[i:i + ncols].cpu(), xhat[i:i + ncols].cpu()]
    labels = ["original", "rebuilt"] * (len(rows) // 2)
    save_grid(torch.cat(rows), path, title, ncols=ncols, row_labels=labels)


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/generation.yaml")
    ap.add_argument("--npz", default="/content/t13_subset.npz")
    ap.add_argument("--ckpt", required=True, help="path to the .pt file")
    ap.add_argument("--tag", required=True, help="vae or vaegan")
    ap.add_argument("--member", default="Maged Sobhy")
    ap.add_argument("--subset", default=None,
                    help="index file for the class fit (10%% setting)")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    seed = cfg["seed"]
    seed_everything(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)

    data_sha = sha256_file(args.npz)
    if data_sha != cfg["dataset_sha256"]:
        raise SystemExit(f"wrong dataset file, SHA-256 is {data_sha}")

    run_id = f"gen_{args.tag}_s{seed}" + ("_subset" if args.subset else "")
    record = RunRecord(run_id, args.member, {**vars(args), **cfg}, seed,
                       out_dir=out / "runs")
    try:
        ckpt = Path(args.ckpt)
        model = load_vae(ckpt.stem, ckpt_dir=str(ckpt.parent), device=device)
        d = np.load(args.npz)  # TEST arrays are never read here
        train = GPUData(d["X_train"], d["y_train"], device)
        val = GPUData(d["X_val"], d["y_val"], device)

        codes, labels = encode_means(model, train, cfg["encode_batch_size"])
        codes, labels = codes.cpu().numpy(), labels.cpu().numpy()
        subset = np.load(args.subset) if args.subset else None

        fig = out / "figures"
        suffix = args.tag + ("_subset" if args.subset else "")
        n, bs = cfg["n_grid"], cfg["decode_batch_size"]

        g = torch.Generator().manual_seed(seed)
        z = torch.randn(n, codes.shape[1], generator=g)
        save_grid(decode(model, z, bs), fig / f"gen_{suffix}_prior.png",
                  f"{args.tag}: samples from N(0, I)")

        mean, chol = fit_gaussian(codes, shrink=False,
                                  jitter=cfg["global_jitter"])
        g = torch.Generator().manual_seed(seed)
        z = sample_gaussian(mean, chol, n, g)
        save_grid(decode(model, z, bs), fig / f"gen_{suffix}_gaussian.png",
                  f"{args.tag}: Gaussian fitted to TRAIN latent means")

        k = cfg["n_per_class_grid"]
        gaussians = fit_class_gaussians(codes, labels, subset)
        z, _ = sample_classes(gaussians, k, seed)
        save_grid(decode(model, z, bs), fig / f"gen_{suffix}_per_class.png",
                  f"{args.tag}: one Gaussian per class", ncols=k,
                  row_labels=CLASS_NAMES)

        rec_idx = yaml.safe_load(
            Path("results/figures/recon_indices.json").read_text()
        )["val_indices"]
        save_reconstructions(model, val, rec_idx,
                             fig / f"recon_{suffix}.png",
                             f"{args.tag}: VAL reconstructions")

        mse = recon_mse(model, val)
        record.finish(
            val_recon_mse=mse,
            checkpoint_sha256=sha256_file(ckpt),
            dataset_sha256=data_sha,
            latent_mean_abs=float(np.abs(codes.mean(axis=0)).mean()),
            latent_std=float(codes.std(axis=0).mean()),
        )
        print(f"done: {run_id}  val_recon_mse={mse:.5f}")
    except Exception as e:
        record.finish(status="failed", error=repr(e))
        raise


if __name__ == "__main__":
    main()
