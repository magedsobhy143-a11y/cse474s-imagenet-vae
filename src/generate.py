"""Generate unconditional and class-conditional images from a trained VAE/VAE-GAN."""
import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data import GPUData
from vae import VAE


def load_model(ckpt_path, device):
    state = torch.load(
        ckpt_path, map_location=device, weights_only=False
    )
    model_state = state["model"]
    latent_dim = model_state["encoder.fc_mu.weight"].shape[0]

    model = VAE(latent_dim).to(device)
    model.load_state_dict(model_state)
    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    return model, latent_dim


@torch.no_grad()
def fit_class_gaussians(model, train_data, num_classes, batch_size=256):
    """Fit one diagonal Gaussian to TRAIN latent means for each class."""
    model.eval()
    latent_means = []
    labels = []

    for x, y in train_data.batches(batch_size, shuffle=False):
        mu, _ = model.encoder(x)
        latent_means.append(mu)
        labels.append(y)

    latent_means = torch.cat(latent_means)
    labels = torch.cat(labels)

    distributions = {}

    for class_id in range(num_classes):
        class_means = latent_means[labels == class_id]

        if len(class_means) < 2:
            raise ValueError(
                f"Class {class_id} has fewer than 2 TRAIN examples."
            )

        mean = class_means.mean(dim=0)
        std = class_means.std(dim=0, unbiased=False).clamp_min(1e-6)

        distributions[class_id] = (mean, std)

    return distributions


@torch.no_grad()
def sample_prior(model, n, latent_dim, device):
    z = torch.randn(n, latent_dim, device=device)
    return model.decoder(z)


@torch.no_grad()
def sample_class(model, distribution, n):
    mean, std = distribution
    z = mean.unsqueeze(0) + std.unsqueeze(0) * torch.randn(
        n, mean.shape[0], device=mean.device
    )
    return model.decoder(z)


def save_grid(images, path, columns=8):
    """Save images in [0, 1], NCHW format, as a PNG grid."""
    images = images.detach().cpu().clamp(0, 1)
    images = (images * 255).round().byte()

    n, channels, height, width = images.shape
    rows = (n + columns - 1) // columns

    grid = Image.new(
        "RGB",
        (columns * width, rows * height),
        color=(255, 255, 255),
    )

    for index, image in enumerate(images):
        array = image.permute(1, 2, 0).numpy()

        if channels == 1:
            array = np.repeat(array, 3, axis=2)

        tile = Image.fromarray(array, mode="RGB")
        x = (index % columns) * width
        y = (index // columns) * height
        grid.paste(tile, (x, y))

    os.makedirs(os.path.dirname(path), exist_ok=True)
    grid.save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--name", default="model")
    parser.add_argument("--num_classes", type=int, default=10)
    parser.add_argument("--n_prior", type=int, default=64)
    parser.add_argument("--per_class", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("Generation should run on a CUDA GPU.")

    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print("Loading model...")
    model, latent_dim = load_model(args.ckpt, device)
    print(f"Latent dimension: {latent_dim}")

    print("Loading TRAIN split only...")
    dataset = np.load(args.npz)
    train_data = GPUData(
        dataset["X_train"],
        dataset["y_train"],
        device=device,
    )

    print("Fitting class-conditional diagonal Gaussians...")
    distributions = fit_class_gaussians(
        model,
        train_data,
        args.num_classes,
        args.batch_size,
    )

    output_dir = os.path.join(args.out, args.name)
    os.makedirs(output_dir, exist_ok=True)

    print("Generating unconditional prior samples...")
    prior_images = sample_prior(
        model, args.n_prior, latent_dim, device
    )
    save_grid(
        prior_images,
        os.path.join(output_dir, "prior_samples.png"),
    )

    print("Generating class-conditional samples...")
    for class_id, distribution in distributions.items():
        images = sample_class(
            model,
            distribution,
            args.per_class,
        )
        save_grid(
            images,
            os.path.join(
                output_dir,
                f"class_{class_id}_samples.png",
            ),
        )

    print(f"Generation complete: {output_dir}")


if __name__ == "__main__":
    main()
