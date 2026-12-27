"""Training curves and block diagram of the small ResNet (member 1).

Curves are read from results/runs/resnet_t*.json. Run from the repo root:
    python scripts/plot_resnet.py --out results/figures
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="results/runs")
ap.add_argument("--out", default="results/figures")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for t in (1, 2, 3):
    d = json.loads((Path(a.runs) / f"resnet_t{t}_s42.json").read_text())
    h = d["metrics"]["history"]
    label = f"trial {t} (lr={float(d['config']['optimizer']['lr']):g})"
    steps = [r["step"] for r in h]
    for ax, key in zip(axes, ("train_loss", "val_loss", "val_macro_f1")):
        ax.plot(steps, [r[key] for r in h], label=label, linewidth=1.2)
for ax, title in zip(axes, ("TRAIN loss", "VAL loss", "VAL macro-F1")):
    ax.set_title(title)
    ax.set_xlabel("step")
    ax.grid(alpha=0.3)
    ax.legend()
fig.suptitle("Small ResNet, AdamW, seed 42")
fig.tight_layout()
fig.savefig(out / "resnet_small_curves.png", dpi=200)

blocks = [
    ("Input", "3 x 64 x 64"),
    ("Stem: 3x3 conv, BN, ReLU", "32 x 64 x 64"),
    ("Stage 1: 2 residual blocks, stride 1", "32 x 64 x 64"),
    ("Stage 2: 2 residual blocks, stride 2", "64 x 32 x 32"),
    ("Stage 3: 2 residual blocks, stride 2", "128 x 16 x 16"),
    ("Stage 4: 2 residual blocks, stride 2", "256 x 8 x 8"),
    ("Global average pooling", "256"),
    ("Linear", "10 classes"),
]
fig, ax = plt.subplots(figsize=(10, 8))
ax.set_xlim(0, 10)
ax.set_ylim(0, 9)
ax.axis("off")


def box(x, y, w, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, 0.65, boxstyle="round,pad=0.04",
                                fc=color, ec="black"))
    ax.text(x + w / 2, y + 0.325, text, ha="center", va="center", fontsize=9)


def arrow(p, q, **kw):
    ax.annotate("", xy=q, xytext=p,
                arrowprops=dict(arrowstyle="->", color="black", **kw))


for i, (name, shape) in enumerate(blocks):
    y = 8.1 - i * 1.1
    box(0.2, y, 4.6, f"{name}\n{shape}", "#dbe9f6")
    if i < len(blocks) - 1:
        arrow((2.5, y - 0.04), (2.5, y - 0.41))

ax.text(7.6, 8.5, "Residual block", ha="center", fontsize=11, weight="bold")
inner = ["input x", "3x3 conv (stride s), BN, ReLU", "3x3 conv, BN",
         "add skip, ReLU"]
for i, text in enumerate(inner):
    y = 7.5 - i * 1.1
    box(5.7, y, 3.4, text, "#fdebd0")
    if i < len(inner) - 1:
        arrow((7.4, y - 0.04), (7.4, y - 0.41))
ax.plot([9.14, 9.6, 9.6], [7.82, 7.82, 4.52], color="black", lw=1)
arrow((9.6, 4.52), (9.14, 4.52))
ax.text(7.4, 3.4, "skip: identity, or 1x1 conv + BN\nwhen the shape changes",
        ha="center", fontsize=9)
ax.text(7.4, 1.6, "2,797,610 parameters", ha="center", fontsize=10)
fig.tight_layout()
fig.savefig(out / "resnet_small_block_diagram.png", dpi=200)
