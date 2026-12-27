import json
import matplotlib.pyplot as plt

files = {
    "SGD": [
        "results/runs/sgd_resnet_lr0.01_s42.json",
        "results/runs/sgd_resnet_lr0.03_s42.json",
        "results/runs/sgd_resnet_lr0.1_s42.json",
    ],
    "Adam": [
        "results/runs/adam_resnet_lr0.0003_s42.json",
        "results/runs/adam_resnet_lr0.001_s42.json",
        "results/runs/adam_resnet_lr0.003_s42.json",
    ],
    "AdamW": [
        "results/runs/resnet_t1_s42.json",
        "results/runs/resnet_t2_s42.json",
        "results/runs/resnet_t3_s42.json",
    ],
    "RMSprop": [
        "results/runs/rmsprop_resnet_lr1e-4_s42.json",
        "results/runs/rmsprop_resnet_lr3e-4_s42.json",
        "results/runs/rmsprop_resnet_lr1e-3_s42.json",
    ],
    "NAdam": [
        "/tmp/nadam1.json",
        "/tmp/nadam2.json",
        "/tmp/nadam3.json",
    ],
}

for optimizer, paths in files.items():
    points = []
    for path in paths:
        with open(path) as f:
            d = json.load(f)

        lr = d["config"]["optimizer"]["lr"]
        best = max(d["metrics"]["history"], key=lambda x: x["val_acc"])
        points.append((lr, best["val_acc"] * 100))

    points.sort()
    x, y = zip(*points)
    plt.plot(x, y, marker="o", label=optimizer)

plt.xscale("log")
plt.xlabel("Learning Rate")
plt.ylabel("Best Validation Accuracy (%)")
plt.title("Validation Accuracy vs Learning Rate")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("results/plots/accuracy_vs_learning_rate.png", dpi=300)
plt.show()
