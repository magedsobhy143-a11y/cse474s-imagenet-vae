"""Train a VAE-GAN initialized from the selected VAE checkpoint.

The VAE encoder/decoder are saved under the standard "model" key.
The discriminator and its optimizer are stored in "extra" for resuming.
"""

import argparse
import csv
import os
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import RunRecord, save_ckpt, load_ckpt, seed_everything
from data import load_t13
from vae import VAE, vae_loss
from discriminator import Discriminator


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


def main():
    parser = argparse.ArgumentParser(
        description="Train a VAE-GAN from the selected VAE checkpoint."
    )

    parser.add_argument("--npz", required=True)
    parser.add_argument("--init_ckpt", required=True)
    parser.add_argument("--ckpt", required=True)

    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--bs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--lr_g", type=float, default=1e-4)
    parser.add_argument("--lr_d", type=float, default=5e-5)

    parser.add_argument("--lambda_adv", type=float, default=0.01)
    parser.add_argument("--lambda_recon", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=1.0)

    parser.add_argument(
        "--curves",
        default="results/curves/member5_vaegan_baseline.csv",
    )
    parser.add_argument("--member", default="Member 5")
    parser.add_argument("--run_id", default="member5_vaegan_baseline")

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for this experiment.")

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

    # Generator optimizer updates both the encoder and decoder.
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

            for x, _ in data["train"].batches(
                args.bs,
                shuffle=True,
            ):
                batch_size = len(x)

                real_targets = torch.full(
                    (batch_size,),
                    0.9,
                    device=device,
                )
                fake_targets = torch.zeros(
                    batch_size,
                    device=device,
                )
                generator_targets = torch.ones(
                    batch_size,
                    device=device,
                )

                # -------------------------------------------------
                # 1. Discriminator update
                # -------------------------------------------------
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

                # Track discriminator classification behavior.
                epoch_d_real_correct += (
                    (real_logits.detach() > 0).sum().item()
                )
                epoch_d_fake_correct += (
                    (fake_logits.detach() < 0).sum().item()
                )

                # -------------------------------------------------
                # 2. Generator (encoder + decoder) update
                # -------------------------------------------------
                opt_g.zero_grad(set_to_none=True)

                for parameter in discriminator.parameters():
                    parameter.requires_grad_(False)

                # Recompute the VAE output after the D update.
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

                # -------------------------------------------------
                # 3. Accumulate metrics
                # -------------------------------------------------
                epoch_d += d_loss.detach().item() * batch_size
                epoch_d_real += d_real.detach().item() * batch_size
                epoch_d_fake += d_fake.detach().item() * batch_size
                epoch_g += g_loss.detach().item() * batch_size
                epoch_g_adv += g_adv.detach().item() * batch_size
                epoch_recon += recon_loss.detach().item() * batch_size
                epoch_kl += kl_loss.detach().item() * batch_size

                n_seen += batch_size
                step += 1

            # -----------------------------------------------------
            # 4. Epoch metrics
            # -----------------------------------------------------
            metrics = {
                "train_d_loss": epoch_d / n_seen,
                "train_d_real_loss": epoch_d_real / n_seen,
                "train_d_fake_loss": epoch_d_fake / n_seen,
                "train_g_loss": epoch_g / n_seen,
                "train_g_adv_loss": epoch_g_adv / n_seen,
                "train_recon_loss": epoch_recon / n_seen,
                "train_kl_loss": epoch_kl / n_seen,
                "train_d_real_accuracy": (
                    epoch_d_real_correct / n_seen
                ),
                "train_d_fake_accuracy": (
                    epoch_d_fake_correct / n_seen
                ),
            }

            # Validation reconstruction uses the encoder mean (mu).
            val_metrics = evaluate(vae, data["val"])
            metrics.update(val_metrics)

            # This is a warning heuristic, not proof of mode collapse.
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

            # The "model" key contains only VAE encoder/decoder weights.
            # Discriminator state is kept separately in "extra".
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
        print(f"Loss history: {args.curves}")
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
