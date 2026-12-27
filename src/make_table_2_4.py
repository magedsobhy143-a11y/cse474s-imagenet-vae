"""Table 2.4 and the ratio 0 vs. 1 figure, built only from results/runs."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METRICS = ["val_acc", "val_macro_f1", "test_acc", "test_macro_f1"]
rows, stats = [], {}
for ratio in (0, 1):
    runs = [json.loads(Path(f"results/runs/step5_r{ratio}_s{s}.json")
                       .read_text()) for s in (42, 123, 2026)]
    assert all(r["status"] == "done" for r in runs), "unfinished run"
    row = {"ratio": ratio}
    for m in METRICS:
        if all(m in r["metrics"] for r in runs):
            v = 100 * np.array([r["metrics"][m] for r in runs])
            stats[ratio, m] = (v.mean(), v.std(ddof=1))
            row[m + "_pct"] = f"{v.mean():.2f} ± {v.std(ddof=1):.2f}"
        else:
            row[m + "_pct"] = ""  # TEST not evaluated yet
    rows.append(row)

with open("results/table_2_4.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(Path("results/table_2_4.csv").read_text(encoding="utf-8"))

shown = [m for m in METRICS if (0, m) in stats and (1, m) in stats]
x = np.arange(len(shown))
plt.figure(figsize=(7, 4))
for ratio, dx in ((0, -0.2), (1, 0.2)):
    plt.bar(x + dx, [stats[ratio, m][0] for m in shown], 0.4,
            yerr=[stats[ratio, m][1] for m in shown], capsize=4,
            label=f"ratio {ratio}")
plt.xticks(x, shown)
plt.ylabel("% (mean ± std, 3 seeds)")
plt.ylim(0, 100)
plt.legend()
plt.tight_layout()
Path("results/figures").mkdir(parents=True, exist_ok=True)
plt.savefig("results/figures/step5_ratio.png", dpi=150)
