"""Table 2.1 (classifiers), built from results/runs/*.json.

The best trial of each new model is picked by VAL macro-F1. TEST cells stay
empty until evaluate.py has written test_acc into the run record. The
pretrained ResNet-18 is the Milestone 1 reference and is reported on TEST only.
"""
import csv
import json
from pathlib import Path

RUNS = Path("results/runs")
MODELS = [  # label, run-record file pattern
    ("Small ResNet", "resnet_t*.json"),
    ("Small MobileNetV2", "mobilenetv2_member2_trial*.json"),
    ("Small ViT", "vit_t*.json"),
    ("M1 Supervised Baseline", "baseline_adamw_s42.json"),
    ("M1 Fine-tuned Encoder", "finetuned_adamw_s42.json"),
]


def percent(value):
    return "" if value is None else f"{100 * value:.2f}"


rows = []
for label, pattern in MODELS:
    records = [json.loads(p.read_text()) for p in RUNS.glob(pattern)]
    best = max((r for r in records if r["status"] == "done"),
               key=lambda r: r["metrics"]["val_macro_f1"])
    m = best["metrics"]
    rows.append({
        "model": label, "run_id": best["run_id"], "trials": len(records),
        "val_acc": percent(m["val_acc"]),
        "val_macro_f1": percent(m["val_macro_f1"]),
        "test_acc": percent(m.get("test_acc")),
        "test_macro_f1": percent(m.get("test_macro_f1")),
        "parameters": m["parameters"],
        "train_time_s": f"{best['train_time_s']:.1f}",
        "peak_gpu_mb": f"{best['peak_mem_mb']:.0f}",
        "inference_ms": m.get("inference_ms_per_image", ""),
    })

with open("results/classification/final_test_results.csv") as f:
    ref = next(r for r in csv.DictReader(f) if r[""] == "ResNet-18")
row = dict.fromkeys(rows[0], "")
row.update(model="ResNet-18 (ImageNet pretrained, M1)",
           test_acc=f"{float(ref['test_accuracy_%']):.2f}",
           test_macro_f1=f"{float(ref['test_macro_f1_%']):.2f}")
rows.append(row)

with open("results/table_2_1.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
