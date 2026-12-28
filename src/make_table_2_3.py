"""Table 2.3 (generation, VAE vs. VAE-GAN) built only from results/runs/*.json."""
import argparse
import csv
import json
from pathlib import Path

CLF = "sgd_resnet_lr0.03_s42"
KINDS = {"prior": "N(0, I)", "gaussian": "fitted Gaussian",
         "class": "class-conditional"}


def load(path):
    return json.loads(Path(path).read_text())


def build_rows(runs, vaegan_record, clf=CLF):
    models = {
        "vae": ("VAE", runs / "vae_lat256_b1_wu1_s0.json"),
        "vaegan": ("VAE-GAN", Path(vaegan_record)),
    }
    rows = []
    for tag, (name, train_path) in models.items():
        ev = load(runs / f"eval_{tag}_{clf}_s0.json")["metrics"]
        gen = load(runs / f"gen_{tag}_s0.json")["metrics"]
        train_s = load(train_path)["train_time_s"]
        for kind, label in KINDS.items():
            row = {"model": name, "samples": label}
            for n in (5000, 10000):
                row[f"fid_{n}"] = round(ev[f"fid_{kind}_{n}"], 2)
                row[f"kid_{n}"] = round(ev[f"kid_{kind}_{n}"], 4)
            row["agreement_pct"] = (round(100 * ev["agreement"], 2)
                                    if kind == "class" else "")
            row["val_recon_mse"] = round(gen["val_recon_mse"], 5)
            row["training_time_s"] = round(train_s, 1)
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--vaegan-train-record",
                    default="results/runs/member5_vaegan_final.json")
    ap.add_argument("--out", default="results/table_2_3.csv")
    a = ap.parse_args()
    rows = build_rows(Path(a.runs), a.vaegan_train_record)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(Path(a.out).read_text())


if __name__ == "__main__":
    main()
