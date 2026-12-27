"""Step 5: best classifier on 10% labels, without and with VAE images.

Run from the repository root. ratio 0 = real 10% only; ratio 1 = one generated
image per real image, equal per class. The class Gaussians are fitted on the
10% subset only. Training uses the shared trainer with a fixed number of steps.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from data import GPUData
from generate import (decode, fit_class_gaussians, sample_classes,
                      sha256_file, to_uint8_nhwc)
from train import load_config, train
from vae_io import encode_means, load_vae


def build_data(npz, idx_path, ckpt, ratio, seed, out_path):
    d = np.load(npz)
    idx = np.load(idx_path)
    X, y = d["X_train"][idx], d["y_train"][idx]
    n_real = len(X)
    if ratio:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt = Path(ckpt)
        vae = load_vae(ckpt.stem, ckpt_dir=str(ckpt.parent), device=device)
        codes, labels = encode_means(vae, GPUData(X, y, device))
        gaussians = fit_class_gaussians(codes.cpu().numpy(),
                                        labels.cpu().numpy())
        z, fake_y = sample_classes(gaussians, round(n_real * ratio / 10), seed)
        X = np.concatenate([X, to_uint8_nhwc(decode(vae, z))])
        y = np.concatenate([y, fake_y.numpy()])
    np.savez(out_path, X_train=X, y_train=y,
             **{k: d[k] for k in ("X_val", "y_val", "X_test", "y_test")})
    return n_real, len(X) - n_real


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/resnet_small.yaml")
    ap.add_argument("--data", default="/content/t13_subset.npz")
    ap.add_argument("--vae-ckpt", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--member", default="Tarek Elsawy")
    ap.add_argument("--ratios", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--tag", default="step5")
    ap.add_argument("--set", nargs="*", default=[], metavar="key=value")
    a = ap.parse_args()

    for ratio in a.ratios:
        for seed in a.seeds:
            run_id = f"{a.tag}_r{ratio}_s{seed}"
            cfg = load_config(a.config, a.set)
            cfg["seed"] = seed
            # fixed number of steps: early stopping can never trigger
            cfg["train"]["patience"] = cfg["train"]["max_steps"]
            tmp = f"/tmp/{run_id}.npz"
            n_real, n_fake = build_data(
                a.data, "results/splits/train_10pct_idx.npy", a.vae_ckpt,
                ratio, seed, tmp)
            cfg["step5"] = {
                "ratio": ratio, "n_real": n_real, "n_synthetic": n_fake,
                "vae_sha256": sha256_file(a.vae_ckpt) if ratio else None}
            record = Path("results/runs") / f"{run_id}.json"
            if record.exists() and '"status": "done"' in record.read_text():
                print(run_id, "already finished, skipping")
                continue
            print(run_id, "real", n_real, "synthetic", n_fake)
            train(cfg, run_id, a.member, tmp, a.ckpt_dir)


if __name__ == "__main__":
    main()
