"""Step 3 evaluation: FID, KID, classifier agreement and copy check.

FID and KID use one implementation for every model: torchmetrics
(FrechetInceptionDistance, KernelInceptionDistance) with the pretrained
Inception-v3 from torch-fidelity. That network is used for these two metrics
only. The real images are all TRAIN images.

FID is biased upwards for small samples: the 2048-dimensional mean and
covariance are estimated with noise, and that noise adds to the distance.
Compare FID values only at the same number of images. KID is unbiased.

Agreement: share of class-conditional samples that the classifier predicts as
the intended class. Copy check: nearest TRAIN image (pixel RMSE) of generated
images, compared with the same distance for real VAL images.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torchmetrics
import yaml
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.kid import KernelInceptionDistance

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate as gen
from common import RunRecord, seed_everything
from data import GPUData
from m2_models import build_model
from vae_io import encode_means, load_vae

KINDS = ("prior", "gaussian", "class")


def make_samples(model, kind, n, seed, global_fit, class_fits, bs):
    """uint8 NCHW images on the CPU and intended labels (None if unlabelled)."""
    labels = None
    if kind == "class":
        z, labels = gen.sample_classes(class_fits, n // gen.NUM_CLASSES, seed)
    else:
        g = torch.Generator().manual_seed(seed)
        if kind == "prior":
            z = torch.randn(n, len(global_fit[0]), generator=g)
        else:
            z = gen.sample_gaussian(*global_fit, n, g)
    images = gen.decode(model, z, bs)
    return (images * 255).round().byte(), labels


def feed(metric, images, real, device, bs):
    for i in range(0, len(images), bs):
        metric.update(images[i:i + bs].to(device), real=real)


def load_classifier(path, device):
    """Best checkpoint written by src/train.py."""
    state = torch.load(path, map_location=device, weights_only=False)
    cfg = dict(state["extra"]["config"]["model"], vae_ckpt=None)
    model = build_model(cfg).to(device)
    model.load_state_dict(state["model"])
    return model.eval()


@torch.no_grad()
def predict(model, images, device, bs=256):
    return torch.cat([
        model(images[i:i + bs].to(device).float() / 255.0).argmax(1).cpu()
        for i in range(0, len(images), bs)])


def nearest_train(queries, train, device, bs=200):
    """Pixel RMSE (images in [0, 1]) and index of the closest TRAIN image."""
    ref = train.to(device).flatten(1).float() / 255.0
    dist, index = [], []
    for i in range(0, len(queries), bs):
        q = queries[i:i + bs].to(device).flatten(1).float() / 255.0
        d, j = torch.cdist(q, ref).min(dim=1)
        dist.append(d.cpu() / ref.shape[1] ** 0.5)
        index.append(j.cpu())
    return torch.cat(dist), torch.cat(index)


def save_copy_check(samples, labels, train, device, path, title):
    """Fixed choice, no cherry-picking: the first sample of every class, then
    the ten samples that are closest to any TRAIN image."""
    first = torch.tensor([int((labels == c).nonzero()[0])
                          for c in range(gen.NUM_CLASSES)])
    dist, index = nearest_train(samples, train, device)
    closest = torch.argsort(dist)[:10]
    rows = []
    for pick in (first, closest):
        rows += [samples[pick], train[index[pick]]]
    names = ["per class", "nearest TRAIN", "10 closest", "nearest TRAIN"]
    gen.save_grid(torch.cat(rows).float() / 255.0, path, title,
                  ncols=10, row_labels=names)
    return dist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/generation.yaml")
    ap.add_argument("--npz", default="/content/t13_subset.npz")
    ap.add_argument("--ckpt", required=True, help="VAE or VAE-GAN .pt file")
    ap.add_argument("--classifier", required=True, help="*_best.pt file")
    ap.add_argument("--tag", required=True, help="vae or vaegan")
    ap.add_argument("--member", default="Maged Sobhy")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    seed = cfg["seed"]
    seed_everything(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)

    if gen.sha256_file(args.npz) != cfg["dataset_sha256"]:
        raise SystemExit("wrong dataset file")

    clf_name = Path(args.classifier).stem.replace("_best", "")
    run_id = f"eval_{args.tag}_{clf_name}_s{seed}"
    record = RunRecord(run_id, args.member, {**vars(args), **cfg}, seed,
                       out_dir=out / "runs")
    try:
        ckpt = Path(args.ckpt)
        model = load_vae(ckpt.stem, ckpt_dir=str(ckpt.parent), device=device)
        d = np.load(args.npz)  # TEST arrays are never read here
        train = GPUData(d["X_train"], d["y_train"], device)
        codes, labels = encode_means(model, train, cfg["encode_batch_size"])
        codes, labels = codes.cpu().numpy(), labels.cpu().numpy()
        global_fit = gen.fit_gaussian(codes, shrink=False,
                                      jitter=cfg["global_jitter"])
        class_fits = gen.fit_class_gaussians(codes, labels)
        real = train.X.cpu()

        bs = cfg["inception_batch_size"]
        fid = FrechetInceptionDistance(
            feature=2048, reset_real_features=False).to(device)
        kid = KernelInceptionDistance(
            subset_size=cfg["kid_subset_size"],
            reset_real_features=False).to(device)
        feed(fid, real, True, device, bs)
        feed(kid, real, True, device, bs)

        clf = load_classifier(args.classifier, device)
        val_pred = predict(clf, torch.from_numpy(d["X_val"]).permute(
            0, 3, 1, 2), device)
        metrics = {
            "library": f"torchmetrics {torchmetrics.__version__}",
            "real_images": len(real),
            "classifier_val_accuracy": float(
                (val_pred.numpy() == d["y_val"]).mean()),
        }

        sizes = cfg["fid_sizes"]
        for n in sizes:
            for kind in KINDS:
                images, intended = make_samples(
                    model, kind, n, seed, global_fit, class_fits,
                    cfg["decode_batch_size"])
                fid.reset()
                kid.reset()
                feed(fid, images, False, device, bs)
                feed(kid, images, False, device, bs)
                kid_mean, kid_std = kid.compute()
                metrics[f"fid_{kind}_{n}"] = float(fid.compute())
                metrics[f"kid_{kind}_{n}"] = float(kid_mean)
                metrics[f"kid_std_{kind}_{n}"] = float(kid_std)
                print(f"{kind:8s} n={n}  FID={metrics[f'fid_{kind}_{n}']:.2f}"
                      f"  KID={float(kid_mean):.4f}", flush=True)

                if kind == "class" and n == sizes[0]:
                    pred = predict(clf, images, device)
                    hit = pred == intended
                    metrics["agreement"] = float(hit.float().mean())
                    metrics["agreement_per_class"] = {
                        name: float(hit[intended == c].float().mean())
                        for c, name in enumerate(gen.CLASS_NAMES)}
                    dist = save_copy_check(
                        images, intended, real, device,
                        out / "figures" / f"copy_check_{args.tag}.png",
                        f"{args.tag}: generated vs. nearest TRAIN image")
                    val_dist, _ = nearest_train(torch.from_numpy(
                        d["X_val"]).permute(0, 3, 1, 2), real, device)
                    metrics["nn_rmse_generated_median"] = float(dist.median())
                    metrics["nn_rmse_generated_min"] = float(dist.min())
                    metrics["nn_rmse_val_median"] = float(val_dist.median())
                    metrics["nn_rmse_val_min"] = float(val_dist.min())
                    print(f"agreement={metrics['agreement']:.4f}", flush=True)

        record.finish(checkpoint_sha256=gen.sha256_file(args.ckpt),
                      classifier_sha256=gen.sha256_file(args.classifier),
                      **metrics)
        print("done:", run_id)
    except Exception as e:
        record.finish(status="failed", error=repr(e))
        raise


if __name__ == "__main__":
    main()
