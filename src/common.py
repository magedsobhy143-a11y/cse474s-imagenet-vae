"""Shared helpers: seeding, run records, checkpoints with resume."""
import json
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _git(*args):
    try:
        out = subprocess.check_output(
            ["git", *args], text=True, stderr=subprocess.DEVNULL
        )
        return out.strip()
    except Exception:
        return "unknown"


class RunRecord:
    """One JSON file per run in results/runs/."""

    def __init__(self, run_id, member, config, seed,
                 out_dir="results/runs"):
        self.path = Path(out_dir) / f"{run_id}.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self.d = json.loads(self.path.read_text())
            self.d["sessions"] += 1
        else:
            self.d = {
                "run_id": run_id,
                "member": member,
                "config": config,
                "seed": seed,
                "train_time_s": 0.0,
                "peak_mem_mb": 0.0,
                "metrics": {},
                "status": "running",
                "sessions": 1,
            }
        commit = os.environ.get("GIT_COMMIT") or _git("rev-parse", "HEAD")
        self.d["commit"] = commit
        if torch.cuda.is_available():
            self.d["gpu"] = torch.cuda.get_device_name(0)
        else:
            self.d["gpu"] = "cpu"
        self._last = time.time()
        self.save()

    def save(self, **metrics):
        now = time.time()
        self.d["train_time_s"] += now - self._last
        self._last = now
        if torch.cuda.is_available():
            peak = torch.cuda.max_memory_allocated() / 2**20
            self.d["peak_mem_mb"] = max(self.d["peak_mem_mb"], peak)
        self.d["metrics"].update(metrics)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.d, indent=2))
        os.replace(tmp, self.path)

    def finish(self, status="done", **metrics):
        # also use "failed" or "abandoned": those runs must be recorded too
        self.d["status"] = status
        self.save(**metrics)


def save_ckpt(path, model, opt, sched=None, epoch=0, step=0, **extra):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model": model.state_dict(),
        "opt": opt.state_dict(),
        "sched": sched.state_dict() if sched is not None else None,
        "epoch": epoch,
        "step": step,
        "extra": extra,
    }
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_ckpt(path, model, opt, sched=None, device="cuda"):
    """Returns (epoch, step, extra); (0, 0, {}) if no checkpoint yet."""
    path = Path(path)
    if not path.exists():
        return 0, 0, {}
    s = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(s["model"])
    opt.load_state_dict(s["opt"])
    if sched is not None and s["sched"] is not None:
        sched.load_state_dict(s["sched"])
    return s["epoch"], s["step"], s["extra"]
