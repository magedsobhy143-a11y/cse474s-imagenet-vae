
import os
import json
import time
import argparse
import random

import numpy as np
import torch
import torch.nn as nn

from src.autoencoder import Autoencoder
from src.data import load_t13


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def select_device(requested):
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    return torch.device(requested)


def add_noise(x, noise_std, generator=None):
    noise = torch.randn(
        x.shape,
        generator=generator,
        device=x.device,
        dtype=x.dtype,
    ) * noise_std

    return (x + noise).clamp(0.0, 1.0)


def train_one_epoch(
    model,
    data,
    optimizer,
    criterion,
    batch_size,
    denoising,
    noise_std,
    device,
):
    model.train()

    total_loss = 0.0
    total_images = 0

    for clean_x, _ in data.batches(batch_size, shuffle=True):
        clean_x = clean_x.to(device)

        if denoising:
            x = add_noise(clean_x, noise_std)
        else:
            x = clean_x

        optimizer.zero_grad(set_to_none=True)

        reconstruction = model(x)
        loss = criterion(reconstruction, clean_x)

        loss.backward()
        optimizer.step()

        count = clean_x.size(0)
        total_loss += loss.item() * count
        total_images += count

    return total_loss / total_images


def validate(
    model,
    data,
    criterion,
    batch_size,
    denoising=False,
    noise_std=0.1,
    seed=10042,
):
    model.eval()

    total_loss = 0.0
    total_images = 0

    # Reinitialize the generator on every validation call.
    # This ensures that the same validation noise is used each epoch.
    generator = torch.Generator(device=data.X.device)
    generator.manual_seed(seed)

    with torch.no_grad():
        for clean_x, _ in data.batches(batch_size, shuffle=False):

            if denoising:
                x = add_noise(clean_x, noise_std, generator)
            else:
                x = clean_x

            reconstruction = model(x)

            # Always compare against the original clean image.
            loss = criterion(reconstruction, clean_x)

            count = clean_x.size(0)
            total_loss += loss.item() * count
            total_images += count

    return total_loss / total_images


def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    epoch,
    best_val_mse,
    history,
    config,
):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "epoch": epoch,
            "best_val_mse": best_val_mse,
            "history": history,
            "config": config,
        },
        path,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Train a deterministic convolutional Autoencoder."
    )

    parser.add_argument(
        "--npz",
        type=str,
        default="/kaggle/input/datasets/ahmedamradly/project-data/t13_subset.npz",
    )
    parser.add_argument("--latent", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--bs", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--member", type=str, default="Ahmed")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--run_id", type=str, default="ae_baseline")
    parser.add_argument(
        "--ckpt_dir",
        type=str,
        default="checkpoints/autoencoder",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--denoising", action="store_true")
    parser.add_argument("--noise_std", type=float, default=0.1)

    args = parser.parse_args()

    if args.latent <= 0:
        raise ValueError("Latent dimension must be positive.")

    if args.epochs <= 0 or args.bs <= 0:
        raise ValueError("Epochs and batch size must be positive.")

    if args.lr <= 0:
        raise ValueError("Learning rate must be positive.")

    if args.denoising and args.noise_std <= 0:
        raise ValueError("Denoising requires noise_std > 0.")

    if args.noise_std < 0:
        raise ValueError("Noise standard deviation cannot be negative.")

    seed_everything(args.seed)
    device = select_device(args.device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    print("\nDETERMINISTIC AUTOENCODER TRAINING", flush=True)
    print(f"Run: {args.run_id}", flush=True)
    print(f"Device: {device}", flush=True)
    print(f"Latent dimension: {args.latent}", flush=True)
    print(f"Epochs: {args.epochs}", flush=True)
    print(f"Batch size: {args.bs}", flush=True)
    print(f"Learning rate: {args.lr}", flush=True)
    print(f"Denoising: {args.denoising}", flush=True)
    print(f"Noise std: {args.noise_std if args.denoising else 0.0}", flush=True)
    print("=" * 55, flush=True)

    # Load the dataset. TEST is not used for training or model selection.
    datasets = load_t13(args.npz, device=str(device))

    train_data = datasets["train"]
    val_data = datasets["val"]

    print(f"Training images: {len(train_data)}", flush=True)
    print(f"Validation images: {len(val_data)}", flush=True)

    model = Autoencoder(latent=args.latent).to(device)

    criterion = nn.MSELoss(reduction="mean")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5,
        min_lr=1e-7,
    )

    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs("results/curves", exist_ok=True)
    os.makedirs("results/metrics", exist_ok=True)

    best_path = os.path.join(
        args.ckpt_dir,
        f"{args.run_id}_best.pt",
    )
    latest_path = os.path.join(
        args.ckpt_dir,
        f"{args.run_id}_latest.pt",
    )
    history_path = os.path.join(
        "results/curves",
        f"{args.run_id}.json",
    )
    metrics_path = os.path.join(
        "results/metrics",
        f"{args.run_id}.json",
    )

    config = {
        "run_id": args.run_id,
        "member": args.member,
        "latent": args.latent,
        "epochs": args.epochs,
        "batch_size": args.bs,
        "learning_rate": args.lr,
        "seed": args.seed,
        "denoising": args.denoising,
        "noise_std": args.noise_std if args.denoising else 0.0,
        "device": str(device),
    }

    history = {
        "train_mse": [],
        "val_mse": [],
        "epoch_time_seconds": [],
    }

    start_epoch = 0
    best_val_mse = float("inf")

    if args.resume:
        if not os.path.exists(latest_path):
            raise FileNotFoundError(
                f"Cannot resume: checkpoint not found: {latest_path}"
            )

        checkpoint = torch.load(
            latest_path,
            map_location=device,
            weights_only=False,
        )

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        start_epoch = checkpoint["epoch"]
        best_val_mse = checkpoint["best_val_mse"]
        history = checkpoint["history"]

        print(f"Resuming from epoch {start_epoch}", flush=True)

    total_start = time.time()

    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()

        train_mse = train_one_epoch(
            model=model,
            data=train_data,
            optimizer=optimizer,
            criterion=criterion,
            batch_size=args.bs,
            denoising=args.denoising,
            noise_std=args.noise_std,
            device=device,
        )

        val_mse = validate(
            model=model,
            data=val_data,
            criterion=criterion,
            batch_size=args.bs,
            denoising=args.denoising,
            noise_std=args.noise_std,
            seed=args.seed + 10000,
        )

        scheduler.step(val_mse)

        epoch_time = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]["lr"]

        history["train_mse"].append(train_mse)
        history["val_mse"].append(val_mse)
        history["epoch_time_seconds"].append(epoch_time)

        print(
            f"Epoch [{epoch + 1}/{args.epochs}] "
            f"Train MSE: {train_mse:.6f} | "
            f"Val MSE: {val_mse:.6f} | "
            f"LR: {current_lr:.2e} | "
            f"Time: {epoch_time:.1f}s",
            flush=True,
        )

        if val_mse < best_val_mse:
            best_val_mse = val_mse

            save_checkpoint(
                best_path,
                model,
                optimizer,
                scheduler,
                epoch + 1,
                best_val_mse,
                history,
                config,
            )

            print("Best checkpoint updated.", flush=True)

        save_checkpoint(
            latest_path,
            model,
            optimizer,
            scheduler,
            epoch + 1,
            best_val_mse,
            history,
            config,
        )

        with open(history_path, "w") as f:
            json.dump(history, f, indent=4)

    total_time = time.time() - total_start

    peak_gpu_memory_mb = 0.0

    if device.type == "cuda":
        peak_gpu_memory_mb = (
            torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        )

    metrics = {
        "config": config,
        "best_validation_mse": best_val_mse,
        "final_training_mse": history["train_mse"][-1],
        "final_validation_mse": history["val_mse"][-1],
        "total_training_time_seconds": total_time,
        "peak_gpu_memory_mb": peak_gpu_memory_mb,
        "epochs_completed": len(history["train_mse"]),
    }

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)

    print("\nTRAINING COMPLETED", flush=True)
    print(f"Best validation MSE: {best_val_mse:.6f}", flush=True)
    print(f"Total training time: {total_time:.1f}s", flush=True)
    print(f"Peak GPU memory: {peak_gpu_memory_mb:.1f} MB", flush=True)
    print(f"Best checkpoint: {best_path}", flush=True)
    print(f"Latest checkpoint: {latest_path}", flush=True)
    print(f"History: {history_path}", flush=True)
    print(f"Metrics: {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
