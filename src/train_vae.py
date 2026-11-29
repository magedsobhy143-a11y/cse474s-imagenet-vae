"""Train one VAE run. Safe to re-run: it resumes from its checkpoint."""
import argparse
import csv
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RunRecord, save_ckpt, load_ckpt, seed_everything
from data import load_t13
from vae import VAE, vae_loss

CKPT_DEFAULT = "/content/drive/MyDrive/CSE474s - ImageNet VAE/checkpoints"


@torch.no_grad()
def evaluate(model, data, bs=500):
    model.eval()
    n = 0
    sse_mu = 0.0
    sse = 0.0
    kl = 0.0
    mus = []
    for x, _ in data.batches(bs):
        xhat, mu, logvar = model(x)
        xmu = model.decoder(mu)  # deterministic reconstruction
        sse_mu += ((xmu - x) ** 2).sum().item()
        _, r, k = vae_loss(x, xhat, mu, logvar, 1.0)
        sse += r.item() * len(x)
        kl += k.item() * len(x)
        mus.append(mu)
        n += len(x)
    mus = torch.cat(mus)
    active = int((mus.var(dim=0) > 0.01).sum().item())
    return {
        "val_recon_mse": sse_mu / (n * 3 * 64 * 64),
        "val_recon_sse": sse / n,
        "val_kl": kl / n,
        "val_neg_elbo": (sse + kl) / n,
        "active_units": active,
    }


def write_history(path, history):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latent", type=int, default=128)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--warmup", type=int, default=1)  # 1 on, 0 off
    ap.add_argument("--warmup_epochs", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--member", default="unknown")
    ap.add_argument("--npz", default="/content/t13_subset.npz")
    ap.add_argument("--ckpt_dir", default=CKPT_DEFAULT)
    ap.add_argument("--run_id", default=None)
    args = ap.parse_args()

    run_id = args.run_id or (
        f"vae_lat{args.latent}_b{args.beta:g}"
        f"_wu{args.warmup}_s{args.seed}"
    )
    dev = "cuda"
    seed_everything(args.seed)
    torch.backends.cudnn.benchmark = True

    data = load_t13(args.npz, dev)
    model = VAE(args.latent).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    ckpt = os.path.join(args.ckpt_dir, run_id + ".pt")
    start, step, extra = load_ckpt(ckpt, model, opt, device=dev)
    history = extra.get("history", [])
    if start > 0:
        print(f"resuming {run_id} from epoch {start}")

    rec = RunRecord(run_id, args.member, vars(args), args.seed)
    n_train = len(data["train"])
    steps_per_epoch = math.ceil(n_train / args.bs)
    warm_steps = max(1, args.warmup_epochs * steps_per_epoch)

    try:
        for epoch in range(start, args.epochs):
            model.train()
            tr_r = torch.zeros((), device=dev)
            tr_k = torch.zeros((), device=dev)
            for x, _ in data["train"].batches(args.bs, shuffle=True):
                beta_t = args.beta
                if args.warmup:
                    beta_t = args.beta * min(1.0, step / warm_steps)
                xhat, mu, logvar = model(x)
                loss, r, k = vae_loss(x, xhat, mu, logvar, beta_t)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                step += 1
                tr_r += r.detach() * len(x)
                tr_k += k.detach() * len(x)

            val = evaluate(model, data["val"])
            row = {
                "epoch": epoch + 1,
                "beta_t": round(beta_t, 4),
                "train_recon_sse": tr_r.item() / n_train,
                "train_kl": tr_k.item() / n_train,
            }
            row.update(val)
            history.append(row)
            write_history(f"results/curves/{run_id}.csv", history)
            save_ckpt(ckpt, model, opt, epoch=epoch + 1, step=step,
                      history=history)
            rec.save(**val)
            print(
                f"ep {epoch + 1:3d}  "
                f"recon_mse {val['val_recon_mse']:.4f}  "
                f"kl {val['val_kl']:.1f}  "
                f"neg_elbo {val['val_neg_elbo']:.1f}  "
                f"active {val['active_units']}"
            )
    except Exception as e:
        rec.finish(status="failed", error=repr(e))
        raise

    final = evaluate(model, data["val"])
    rec.finish(status="done", **final)
    print("done:", run_id, final)


if __name__ == "__main__":
    main()
