"""ViT curves and block diagram (run from the repository root)."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path("results/figures")
OUT.mkdir(parents=True, exist_ok=True)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
keys = [("train_loss", "Train loss"), ("val_loss", "VAL loss"),
        ("val_macro_f1", "VAL macro-F1")]
for i in range(1, 5):
    run = json.loads(Path(f"results/runs/vit_t{i}_s42.json").read_text())
    cfg = run["config"]
    label = (f"T{i}: patch {cfg['model']['patch']}, "
             f"lr {float(cfg['optimizer']['lr']):g}")
    hist = run["metrics"]["history"]
    for ax, (key, title) in zip(axes, keys):
        ax.plot([h["step"] for h in hist], [h[key] for h in hist],
                label=label)
        ax.set(title=title, xlabel="step")
        ax.grid(alpha=0.3)
axes[2].legend()
fig.tight_layout()
fig.savefig(OUT / "vit_curves.png", dpi=150)

blocks = [
    "Image 3x64x64",
    "Patch embedding (4x4 patches)\n256 tokens x 192",
    "Add class token + learned positions\n257 tokens x 192",
    "Encoder block x6\nLayerNorm, 3-head self-attention, residual\n"
    "LayerNorm, MLP (768, GELU), residual",
    "LayerNorm, take class token",
    "Linear: 10 classes",
]
fig, ax = plt.subplots(figsize=(6, 9))
ax.set(xlim=(0, 1), ylim=(0, len(blocks)))
ax.axis("off")
for i, text in enumerate(blocks):
    y = len(blocks) - i - 0.5
    ax.add_patch(FancyBboxPatch(
        (0.06, y - 0.3), 0.88, 0.6, boxstyle="round,pad=0.02",
        facecolor="#e8f0fe", edgecolor="#1a73e8"))
    ax.text(0.5, y, text, ha="center", va="center", fontsize=10)
    if i < len(blocks) - 1:
        ax.annotate("", xy=(0.5, y - 0.68), xytext=(0.5, y - 0.32),
                    arrowprops={"arrowstyle": "->"})
fig.savefig(OUT / "vit_block_diagram.png", dpi=150, bbox_inches="tight")
