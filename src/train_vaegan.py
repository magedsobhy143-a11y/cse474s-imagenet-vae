"""Train a VAE-GAN initialized from the selected VAE checkpoint.

The VAE encoder/decoder are saved under the standard "model" key.
The discriminator and its optimizer are stored in "extra" for resuming.
FID is evaluated after every epoch using at least 2,048 prior samples
against the real TRAIN split.
"""

import argparse
import csv
import json
import os
import sys
import time

import torch
import torch.nn as nn
from torchmetrics.image.fid import FrechetInceptionDistance

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import RunRecord, save_ckpt, load_ckpt, seed_everything
from data import load_t13
from vae import VAE, vae_loss
from discriminator import Discriminator


def parse_args():
    """Load JSON defaults; explicit CLI arguments take precedence."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    known, _ = pre.parse_known_args()

    config = {}
    if known.config:
        with open(known.config, encoding="utf-8") as f:
            config = json.load(f)
        if not isinstance(config, dict):
            raise ValueError("The config JSON root must be an object.")

    parser = argparse.ArgumentParser(
        description="Train a VAE-GAN initialized from the selected VAE checkpoint."
    )
    parser.add_argument("--config", default=known.config)
    parser.add_argument("--npz", default=None)
    parser.add_argument("--init_ckpt", default=None)
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--bs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr_g", type=float, default=1e-4)
    parser.add_argument("--lr_d", type=float, default=2e-5)
    parser.add_argument("--lambda_adv", type=float, default=10.0)
    parser.add_argument("--lambda_recon", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--fid_samples", type=int, default=2048)
    parser.add_argument("--fid_bs", type=int, default=128)
    parser.add_argument("--curves", default="results/curves/member5_vaegan_final.csv")
    parser.add_argument("--member", default="Member 5")
    parser.add_argument("--run_id", default="member5_vaegan_final")

    valid_keys = {a.dest for a in parser._actions}
    unknown = sorted(set(config) - valid_keys)
    if unknown:
        raise ValueError(f"Unknown config keys: {unknown}")

    parser.set_defaults(**config)
    args = parser.parse_args()

    missing = [
        name for name in ("npz", "init_ckpt", "ckpt")
        if not getattr(args, name)
    ]
    if missing:
        parser.error(
            "Missing required settings (provide in JSON or CLI): "
            + ", ".join(missing)
        )
    if args.epochs < 1 or args.bs < 1 or args.fid_bs < 1:
        parser.error("epochs, bs, and fid_bs must be positive.")
    if args.fid_samples < 2048:
        parser.error("fid_samples must be at least 2048.")
    if min(args.lr_g, args.lr_d) <= 0:
        parser.error("Learning rates must be positive.")

    return args


def write_history(path, history):
    """Write per-epoch metrics to a CSV file."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    if not history:
        return

    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


@torch.no_grad()
def evaluate(vae, data, bs=256):
    """Evaluate deterministic reconstruction MSE on the validation split."""
    vae.eval()

    total_sse = 0.0
    total_images = 0

    for x, _ in data.batches(bs):
        mu, _ = vae.encoder(x)
        x_hat = vae.decoder(mu)

        total_sse += ((x_hat - x) ** 2).sum().item()
        total_images += len(x)

    mse = total_sse / (total_images * 3 * 64 * 64)
    return {"val_recon_mse": mse}


@torch.no_grad()
def prepare_real_fid_statistics(fid_metric, train_data, bs):
    """Extract and store Inception statistics from real TRAIN images."""
    print("\nPreparing real TRAIN features for FID...")

    total = 0

    for x, _ in train_data.batches(bs, shuffle=False):
        images = (x.clamp(0, 1) * 255).round().to(torch.uint8)
        fid_metric.update(images, real=True)
        total += len(images)

    print(f"Real TRAIN images used for FID: {total}")
    return total


@torch.no_grad()
def calculate_epoch_fid(vae, fid_metric, num_samples, bs):
    """Calculate prior-sample FID while preserving real TRAIN statistics."""
    was_training = vae.training
    vae.eval()

    # reset() clears generated-image statistics but preserves real statistics.
    fid_metric.reset()

    remaining = num_samples

    while remaining > 0:
        current_bs = min(bs, remaining)

        z = torch.randn(current_bs, vae.latent, device=next(vae.parameters()).device)
        generated = vae.decoder(z)

        generated_uint8 = (
            generated.clamp(0, 1) * 255
        ).round().to(torch.uint8)

        fid_metric.update(generated_uint8, real=False)
        remaining -= current_bs

    value = float(fid_metric.compute().item())

    # Clear generated statistics; retain real TRAIN statistics.
    fid_metric.reset()
    vae.train(was_training)

    return value


def main():
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for this experiment.")

    if args.fid_samples < 2048:
        raise ValueError("--fid_samples must be at least 2048.")

    device = "cuda"

    seed_everything(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.cuda.reset_peak_memory_stats()

    ckpt_directory = os.path.dirname(args.ckpt)
    if ckpt_directory:
        os.makedirs(ckpt_directory, exist_ok=True)

    data = load_t13(args.npz, device)

    # Initialize the VAE from the selected, already-trained VAE checkpoint.
    vae = VAE(latent=256).to(device)

    initial_checkpoint = torch.load(
        args.init_ckpt,
        map_location=device,
        weights_only=False,
    )
    vae.load_state_dict(initial_checkpoint["model"])

    # The discriminator is initialized from scratch.
    discriminator = Discriminator().to(device)

    opt_g = torch.optim.Adam(
        list(vae.encoder.parameters()) + list(vae.decoder.parameters()),
        lr=args.lr_g,
        betas=(0.5, 0.999),
    )

    opt_d = torch.optim.Adam(
        discriminator.parameters(),
        lr=args.lr_d,
        betas=(0.5, 0.999),
    )

    criterion = nn.BCEWithLogitsLoss()

    # Resume only when a VAE-GAN checkpoint already exists.
    start_epoch = 0
    step = 0
    extra = {}

    if os.path.isfile(args.ckpt):
        start_epoch, step, extra = load_ckpt(
            args.ckpt,
            vae,
            opt_g,
            device=device,
        )

        if "discriminator" not in extra or "opt_d" not in extra:
            raise RuntimeError(
                "The existing checkpoint does not contain discriminator "
                "weights and optimizer state."
            )

        discriminator.load_state_dict(extra["discriminator"])
        opt_d.load_state_dict(extra["opt_d"])

        print(f"Resuming from epoch {start_epoch}, step {step}.")

    history = extra.get("history", [])

    record = RunRecord(
        args.run_id,
        args.member,
        vars(args),
        args.seed,
    )

    start_time = time.time()
    final_metrics = {}

    try:
        # FID uses the same Inception-2048 feature extractor throughout.
        fid_metric = FrechetInceptionDistance(
            feature=2048,
            reset_real_features=False,
            normalize=False,
        ).to(device)

        # Real statistics are extracted once from TRAIN only.
        real_count = prepare_real_fid_statistics(
            fid_metric,
            data["train"],
            args.fid_bs,
        )

        for epoch in range(start_epoch, args.epochs):
            vae.train()
            discriminator.train()

            epoch_d = 0.0
            epoch_d_real = 0.0
            epoch_d_fake = 0.0
            epoch_g = 0.0
            epoch_g_adv = 0.0
            epoch_recon = 0.0
            epoch_kl = 0.0

            epoch_d_real_correct = 0
            epoch_d_fake_correct = 0
            n_seen = 0

            for x, _ in data["train"].batches(args.bs, shuffle=True):
                batch_size = len(x)

                real_targets = torch.full(
                    (batch_size,), 0.9, device=device
                )
                fake_targets = torch.zeros(batch_size, device=device)
                generator_targets = torch.ones(batch_size, device=device)

                # 1. Discriminator update.
                opt_d.zero_grad(set_to_none=True)

                with torch.no_grad():
                    x_fake, _, _ = vae(x)

                real_logits = discriminator(x)
                fake_logits = discriminator(x_fake.detach())

                d_real = criterion(real_logits, real_targets)
                d_fake = criterion(fake_logits, fake_targets)
                d_loss = 0.5 * (d_real + d_fake)

                d_loss.backward()
                opt_d.step()

                epoch_d_real_correct += (
                    (real_logits.detach() > 0).sum().item()
                )
                epoch_d_fake_correct += (
                    (fake_logits.detach() < 0).sum().item()
                )

                # 2. Generator (encoder + decoder) update.
                opt_g.zero_grad(set_to_none=True)

                for parameter in discriminator.parameters():
                    parameter.requires_grad_(False)

                x_fake, mu, logvar = vae(x)

                fake_logits_for_g = discriminator(x_fake)
                g_adv = criterion(
                    fake_logits_for_g,
                    generator_targets,
                )

                _, recon_loss, kl_loss = vae_loss(
                    x,
                    x_fake,
                    mu,
                    logvar,
                    args.beta,
                )

                g_loss = (
                    args.lambda_adv * g_adv
                    + args.lambda_recon * recon_loss
                    + args.beta * kl_loss
                )

                g_loss.backward()
                opt_g.step()

                for parameter in discriminator.parameters():
                    parameter.requires_grad_(True)

                # 3. Accumulate metrics.
                epoch_d += d_loss.detach().item() * batch_size
                epoch_d_real += d_real.detach().item() * batch_size
                epoch_d_fake += d_fake.detach().item() * batch_size
                epoch_g += g_loss.detach().item() * batch_size
                epoch_g_adv += g_adv.detach().item() * batch_size
                epoch_recon += recon_loss.detach().item() * batch_size
                epoch_kl += kl_loss.detach().item() * batch_size

                n_seen += batch_size
                step += 1

            # 4. Epoch metrics.
            metrics = {
                "train_d_loss": epoch_d / n_seen,
                "train_d_real_loss": epoch_d_real / n_seen,
                "train_d_fake_loss": epoch_d_fake / n_seen,
                "train_g_loss": epoch_g / n_seen,
                "train_g_adv_loss": epoch_g_adv / n_seen,
                "train_recon_loss": epoch_recon / n_seen,
                "train_kl_loss": epoch_kl / n_seen,
                "train_d_real_accuracy": epoch_d_real_correct / n_seen,
                "train_d_fake_accuracy": epoch_d_fake_correct / n_seen,
            }

            # Validation reconstruction uses encoder mean (mu).
            metrics.update(evaluate(vae, data["val"]))

            # 5. FID against real TRAIN using at least 2,048 prior samples.
            fid_value = calculate_epoch_fid(
                vae,
                fid_metric,
                args.fid_samples,
                args.fid_bs,
            )

            metrics["train_fid_prior"] = fid_value
            metrics["fid_generated_samples"] = args.fid_samples
            metrics["fid_real_train_samples"] = real_count

            # Warning heuristic only; it is not proof of mode collapse.
            possible_dominance = (
                metrics["train_d_loss"] < 0.1
                and metrics["train_g_adv_loss"] > 2.0
            )

            row = {
                "epoch": epoch + 1,
                **metrics,
                "possible_dominance": possible_dominance,
            }

            history.append(row)
            write_history(args.curves, history)

            # "model" contains only VAE encoder/decoder weights.
            # Discriminator state remains in "extra".
            save_ckpt(
                args.ckpt,
                vae,
                opt_g,
                epoch=epoch + 1,
                step=step,
                discriminator=discriminator.state_dict(),
                opt_d=opt_d.state_dict(),
                history=history,
            )

            record.save(
                **metrics,
                possible_dominance=possible_dominance,
            )

            final_metrics = metrics
            elapsed = time.time() - start_time

            print(
                f"Epoch {epoch + 1}/{args.epochs} | "
                f"D: {metrics['train_d_loss']:.4f} | "
                f"G: {metrics['train_g_loss']:.4f} | "
                f"G_adv: {metrics['train_g_adv_loss']:.4f} | "
                f"Recon: {metrics['train_recon_loss']:.4f} | "
                f"Val MSE: {metrics['val_recon_mse']:.6f} | "
                f"FID (n={args.fid_samples}): {fid_value:.4f} | "
                f"Possible D dominance: {possible_dominance} | "
                f"Time: {elapsed:.1f}s"
            )

        peak_mem_mb = (
            torch.cuda.max_memory_allocated() / (1024 ** 2)
        )

        record.finish(
            status="done",
            **final_metrics,
            epochs_completed=args.epochs,
            peak_gpu_memory_mb=peak_mem_mb,
        )

        print("\nTraining completed successfully.")
        print(f"Checkpoint: {args.ckpt}")
        print(f"Loss and FID history: {args.curves}")
        print(f"Peak GPU memory: {peak_mem_mb:.1f} MB")

    except Exception as error:
        peak_mem_mb = (
            torch.cuda.max_memory_allocated() / (1024 ** 2)
        )

        record.finish(
            status="failed",
            error=repr(error),
            epochs_completed=start_epoch + len(history),
            peak_gpu_memory_mb=peak_mem_mb,
        )

        raise


if __name__ == "__main__":
    main()
