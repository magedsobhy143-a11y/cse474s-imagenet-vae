"""Shared Milestone 2 training script (run from the repository root).

    python src/train.py --config configs/resnet_small.yaml \
        --run-id resnet_t1_s42 --member "Your Name" \
        --data /content/t13_subset.npz --ckpt-dir /content/drive/MyDrive/ckpt \
        --set optimizer.lr=0.001 seed=42

Re-running the same command resumes from the last checkpoint.
"""
import argparse
import csv
import datetime
import hashlib
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import accuracy_score, f1_score

from common import RunRecord, load_ckpt, save_ckpt, seed_everything
from data import load_t13
from m2_models import build_model, count_params


def set_key(cfg, dotted, value):
    keys = dotted.split(".")
    for k in keys[:-1]:
        cfg = cfg.setdefault(k, {})
    cfg[keys[-1]] = yaml.safe_load(value)


def load_config(path, overrides=()):
    cfg = yaml.safe_load(Path(path).read_text())
    for item in overrides:
        key, value = item.split("=", 1)
        set_key(cfg, key, value)
    return cfg


def build_optimizer(params, cfg):
    cfg = dict(cfg)
    name = cfg.pop("name")
    # PyYAML reads "1e-3" as a string, so convert numbers explicitly
    cfg = {k: float(v) if isinstance(v, str) else v for k, v in cfg.items()}
    if name == "sgd_nesterov":
        cfg.setdefault("momentum", 0.9)
        return torch.optim.SGD(params, nesterov=True, **cfg)
    classes = {
        "rmsprop": torch.optim.RMSprop,
        "adam": torch.optim.Adam,
        "nadam": torch.optim.NAdam,
        "adamw": torch.optim.AdamW,
    }
    if "beta2" in cfg:
        cfg["betas"] = (0.9, cfg.pop("beta2"))
    return classes[name](params, **cfg)


def build_scheduler(opt, cfg):
    kind = cfg.get("schedule", "constant")
    total = cfg["max_steps"]
    if kind == "constant":
        return torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    if kind == "cosine":
        return torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / total)))
    raise ValueError(f"unknown schedule '{kind}'")


def augment(x, cfg):
    """Random crop (zero padding), horizontal flip and colour jitter."""
    n, c, h, w = x.shape
    dev = x.device
    pad = cfg.get("crop_pad", 0)
    if pad:
        padded = F.pad(x, (pad,) * 4)
        top = torch.randint(0, 2 * pad + 1, (n,), device=dev)
        left = torch.randint(0, 2 * pad + 1, (n,), device=dev)
        rows = top[:, None] + torch.arange(h, device=dev)
        cols = left[:, None] + torch.arange(w, device=dev)
        batch = torch.arange(n, device=dev)[:, None, None]
        x = padded[batch, :, rows[:, :, None], cols[:, None, :]]
        x = x.permute(0, 3, 1, 2)
    if cfg.get("hflip", True):
        flip = torch.rand(n, device=dev) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(3), x)
    j = cfg.get("jitter", 0.0)
    if j:
        def factor():
            return 1 + j * (2 * torch.rand(n, 1, 1, 1, device=dev) - 1)

        def gray(t):
            return (0.299 * t[:, :1] + 0.587 * t[:, 1:2]
                    + 0.114 * t[:, 2:])

        x = (x * factor()).clamp(0, 1)                      # brightness
        mean = gray(x).mean(dim=(1, 2, 3), keepdim=True)
        x = (mean + factor() * (x - mean)).clamp(0, 1)      # contrast
        g = gray(x)
        x = (g + factor() * (x - g)).clamp(0, 1)            # saturation
    return x.contiguous()


@torch.no_grad()
def evaluate(model, data, bs=256):
    model.eval()
    preds, labels, loss = [], [], 0.0
    for x, y in data.batches(bs):
        logits = model(x)
        loss += F.cross_entropy(logits, y, reduction="sum").item()
        preds += logits.argmax(1).tolist()
        labels += y.tolist()
    return {
        "loss": loss / len(labels),
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def register_checkpoint(path, run_id, member, commit,
                        table="results/checkpoints.csv"):
    path = Path(path)
    with open(table, "a", newline="") as f:
        csv.writer(f).writerow([
            run_id, "best VAL macro-F1 checkpoint", commit, str(path),
            sha256(path), path.stat().st_size, member,
            datetime.date.today().isoformat()])


def train(cfg, run_id, member, data_path, ckpt_dir, subset=None,
          device=None, out_dir="results/runs",
          table="results/checkpoints.csv"):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    seed = cfg["seed"]
    seed_everything(seed)
    data = load_t13(data_path, device)
    tr = cfg["train"]
    train_set, val_set = data["train"], data["val"]
    if subset:  # e.g. results/splits/train_10pct_idx.npy
        import numpy as np
        pool = torch.as_tensor(np.load(subset), dtype=torch.long,
                               device=device)
    else:
        pool = torch.arange(len(train_set), device=device)

    model = build_model(cfg["model"]).to(device)
    opt = build_optimizer(model.parameters(), cfg["optimizer"])
    sched = build_scheduler(opt, tr)

    ckpt_dir = Path(ckpt_dir)
    last = ckpt_dir / f"{run_id}_last.pt"
    best_path = ckpt_dir / f"{run_id}_best.pt"
    _, step, state = load_ckpt(last, model, opt, sched, device)
    best_f1 = state.get("best_f1", -1.0)
    best_step = state.get("best_step", 0)
    bad = state.get("bad", 0)
    history = state.get("history", [])

    record_cfg = dict(cfg, subset=str(subset) if subset else None)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    rec = RunRecord(run_id, member, record_cfg, seed, out_dir=out_dir)
    if rec.d["config"] != record_cfg:
        sys.exit(f"run-id {run_id} already used with a different config")
    if rec.d["status"] == "done":
        sys.exit(f"run {run_id} is already finished")
    if rec.d["sessions"] > 1 and step == 0:
        print("warning: no checkpoint found, restarting from step 0")
    rec.save(parameters=count_params(model))

    bs = tr["batch_size"]
    per_epoch = math.ceil(len(pool) / bs)
    order, order_epoch = None, -1
    loss_sum, loss_n = 0.0, 0
    try:
        while step < tr["max_steps"] and bad < tr["patience"]:
            # Everything random depends only on (seed, epoch or step),
            # so a resumed run repeats the uninterrupted one.
            epoch, pos = divmod(step, per_epoch)
            if epoch != order_epoch:
                g = torch.Generator().manual_seed(seed * 100003 + epoch)
                order = pool[torch.randperm(len(pool), generator=g).to(device)]
                order_epoch = epoch
            idx = order[pos * bs:(pos + 1) * bs]
            torch.manual_seed(seed * 1000003 + step)
            x = train_set.X[idx].float().div_(255.0)
            x = augment(x, cfg["augment"])
            model.train()
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), train_set.y[idx])
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            loss_sum += loss.item()
            loss_n += 1

            if step % tr["eval_every"] == 0 or step == tr["max_steps"]:
                val = evaluate(model, val_set)
                row = {"step": step, "train_loss": loss_sum / loss_n,
                       "val_loss": val["loss"], "val_acc": val["accuracy"],
                       "val_macro_f1": val["macro_f1"]}
                history.append(row)
                loss_sum, loss_n = 0.0, 0
                print(" ".join(f"{k}={v:.4f}" if isinstance(v, float)
                               else f"{k}={v}" for k, v in row.items()),
                      flush=True)
                if val["macro_f1"] > best_f1 + tr.get("min_delta", 1e-4):
                    best_f1, best_step, bad = val["macro_f1"], step, 0
                    save_ckpt(best_path, model, opt, sched, step=step,
                              config=cfg, run_id=run_id)
                else:
                    bad += 1
                save_ckpt(last, model, opt, sched, step=step,
                          best_f1=best_f1, best_step=best_step, bad=bad,
                          history=history)
                rec.save(history=history, steps=step, best_step=best_step)
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"loss diverged at step {step}")
    except Exception as e:
        rec.finish("failed", error=repr(e), history=history, steps=step)
        raise

    best = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model"])
    val = evaluate(model, val_set)
    rec.finish("done", val_loss=val["loss"], val_acc=val["accuracy"],
               val_macro_f1=val["macro_f1"], steps=step, best_step=best_step,
               history=history, checkpoint=str(best_path),
               checkpoint_sha256=sha256(best_path))
    register_checkpoint(best_path, run_id, member, rec.d["commit"], table)
    print("done", run_id, val)
    return rec.d


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--member", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--subset", help="index file of a TRAIN subset")
    ap.add_argument("--set", nargs="*", default=[], metavar="key=value")
    a = ap.parse_args()
    train(load_config(a.config, a.set), a.run_id, a.member, a.data,
          a.ckpt_dir, a.subset)
