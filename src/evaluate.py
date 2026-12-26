"""Evaluate a checkpoint on VAL or TEST (run from the repository root).

    python src/evaluate.py --ckpt path/run_best.pt --data t13_subset.npz \
        --split val

TEST is allowed once per final model, so it needs --final-test.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

from data import load_t13
from m2_models import build_model
from train import evaluate, sha256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--final-test", action="store_true")
    a = ap.parse_args()
    if a.split == "test" and not a.final_test:
        sys.exit("TEST is used once per final model: add --final-test")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = torch.load(a.ckpt, map_location=device, weights_only=False)
    cfg = dict(state["extra"]["config"]["model"], vae_ckpt=None)
    record = Path("results/runs") / f"{state['extra']['run_id']}.json"
    run = json.loads(record.read_text()) if record.exists() else None
    if a.split == "test" and run and "test_acc" in run["metrics"]:
        sys.exit(f"TEST already evaluated for {run['run_id']}")

    model = build_model(cfg).to(device)
    model.load_state_dict(state["model"])
    result = evaluate(model, load_t13(a.data, device)[a.split])
    print(json.dumps({"split": a.split, "sha256": sha256(a.ckpt), **result},
                     indent=2))
    if a.split == "test" and run:
        run["metrics"].update(test_acc=result["accuracy"],
                              test_macro_f1=result["macro_f1"])
        record.write_text(json.dumps(run, indent=2))


if __name__ == "__main__":
    main()
