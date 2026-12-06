# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All"
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

# Use the kagglehub client library to attach Kaggle resources like competitions, datasets, and models to your session
# Learn more about kagglehub: https://github.com/Kaggle/kagglehub/blob/main/README.md

import kagglehub
# kagglehub.dataset_download('<owner>/<dataset-slug>')





# Cell 1 — Environment Audit

import os
import sys
import platform
import torch
import numpy as np
import pandas as pd
import sklearn
import PIL

print("=" * 50)
print("ENVIRONMENT AUDIT")
print("=" * 50)

print("Python:", sys.version.split()[0])
print("Platform:", platform.platform())
print("PyTorch:", torch.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Scikit-learn:", sklearn.__version__)
print("Pillow:", PIL.__version__)

print("\n" + "=" * 50)
print("GPU AUDIT")
print("=" * 50)

if torch.cuda.is_available():
    print("CUDA available: YES")
    print("GPU:", torch.cuda.get_device_name(0))
    print("CUDA version:", torch.version.cuda)
    print("GPU count:", torch.cuda.device_count())
    print(
        "GPU memory:",
        round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
        "GB"
    )
else:
    print("CUDA available: NO")
    raise RuntimeError("GPU is not enabled. Enable GPU in Kaggle settings.")

print("\n" + "=" * 50)
print("ATTACHED DATASETS")
print("=" * 50)

input_path = "/kaggle/input"

for item in os.listdir(input_path):
    print(item)


import os

print(os.listdir("/kaggle/input"))


import os

for root, dirs, files in os.walk("/kaggle/input"):
    level = root.replace("/kaggle/input", "").count(os.sep)
    indent = "  " * level

    print(f"{indent}{os.path.basename(root)}/")

    for file in files[:5]:
        print(f"{indent}  {file}")


# Cell 2 — Dataset Archive Inspection

import numpy as np
import os

DATA_DIR = "/kaggle/input/datasets/nourannshahin/cse474s-classifier-assets"

archive_path = os.path.join(DATA_DIR, "t13_subset.npz")

with np.load(archive_path, allow_pickle=False) as data:

    print("Archive contents:")
    print("-" * 50)

    for key in data.files:
        array = data[key]

        print(f"\nKey: {key}")
        print(f"Shape: {array.shape}")
        print(f"Data type: {array.dtype}")

        if array.size < 30:
            print("Values:", array)


# Cell 3 — Dataset Integrity Audit

import numpy as np
import os

archive_path = os.path.join(DATA_DIR, "t13_subset.npz")

with np.load(archive_path, allow_pickle=False) as data:

    X_train = data["X_train"]
    y_train = data["y_train"]

    X_val = data["X_val"]
    y_val = data["y_val"]

    X_test = data["X_test"]
    y_test = data["y_test"]

    train_idx = data["train_idx"]
    val_idx = data["val_idx"]

    names = data["names"]
    test_names = data["test_names"]

    # 1. Class distribution
    print("CLASS DISTRIBUTION")
    print("=" * 50)

    classes = np.unique(np.concatenate([y_train, y_val, y_test]))

    for class_id in classes:
        print(
            f"Class {class_id}: "
            f"Train={np.sum(y_train == class_id)}, "
            f"Val={np.sum(y_val == class_id)}, "
            f"Test={np.sum(y_test == class_id)}"
        )

    # 2. Image value ranges
    print("\nIMAGE VALUE AUDIT")
    print("=" * 50)

    for name, X in [
        ("Train", X_train),
        ("Validation", X_val),
        ("Test", X_test)
    ]:
        print(
            f"{name}: min={X.min()}, max={X.max()}, "
            f"dtype={X.dtype}"
        )

    # 3. Index integrity
    print("\nINDEX INTEGRITY")
    print("=" * 50)

    print("Train indices unique:", len(np.unique(train_idx)) == len(train_idx))
    print("Val indices unique:", len(np.unique(val_idx)) == len(val_idx))
    print("Train/Val overlap:", len(np.intersect1d(train_idx, val_idx)))
    print("Total indices:", len(train_idx) + len(val_idx))

    # 4. Basic dataset checks
    print("\nDATASET CHECKS")
    print("=" * 50)

    print("Train labels valid:", len(y_train) == len(X_train))
    print("Val labels valid:", len(y_val) == len(X_val))
    print("Test labels valid:", len(y_test) == len(X_test))

    print("Train names:", names[:3])
    print("Test names:", test_names[:3])





# Cell 4 — Dataset Configuration

from pathlib import Path

DATA_DIR = Path("/kaggle/input/datasets/nourannshahin/cse474s-classifier-assets")

ARCHIVE_PATH = DATA_DIR / "t13_subset.npz"
VAE_CHECKPOINT_PATH = DATA_DIR / "vae_lat256_b1_wu1_s0.pt"

NUM_CLASSES = 10
IMAGE_SIZE = 64
IMAGE_CHANNELS = 3

BATCH_SIZE = 64

print("Dataset archive exists:", ARCHIVE_PATH.exists())
print("VAE checkpoint exists:", VAE_CHECKPOINT_PATH.exists())
print("Number of classes:", NUM_CLASSES)
print("Image size:", IMAGE_SIZE)
print("Batch size:", BATCH_SIZE)


# Cell 5 — Class Mapping Audit

with np.load(ARCHIVE_PATH, allow_pickle=False) as data:

    class_mapping = {}

    for class_id in range(NUM_CLASSES):

        # Find one training image belonging to this class
        train_position = np.where(data["y_train"] == class_id)[0][0]

        # Map its position to the original dataset index
        original_index = data["train_idx"][train_position]

        # Extract the class name from the original image path
        class_name = data["names"][original_index].split("/")[0]

        class_mapping[class_id] = class_name

print("CLASS ID → CLASS NAME")
print("=" * 50)

for class_id, class_name in class_mapping.items():
    print(f"{class_id}: {class_name}")


# Cell 6 — Dataset Metadata Inspection

import os

for root, dirs, files in os.walk("/kaggle/input"):
    for file in files:
        if file.endswith((".json", ".csv", ".txt")):
            print(os.path.join(root, file))


# Cell 6 — WordNet ID to Class Name Mapping

from torchvision.models import ResNet18_Weights

categories = ResNet18_Weights.DEFAULT.meta["categories"]

# ImageNet class names are stored in the same order as WNIDs
imagenet_wnids = ResNet18_Weights.DEFAULT.meta["categories"]

print("Dataset classes:")
print("=" * 50)

for class_id, wnid in class_mapping.items():
    print(f"{class_id}: {wnid}")


# Cell 7 — VAE Checkpoint Inspection

checkpoint = torch.load(
    VAE_CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=True
)

print("Checkpoint type:", type(checkpoint))

if isinstance(checkpoint, dict):
    print("\nCheckpoint keys:")
    for key, value in checkpoint.items():
        if isinstance(value, dict):
            print(f"{key}: dictionary with {len(value)} entries")
        else:
            print(f"{key}: {type(value)}")

    state_dict = checkpoint.get("model_state_dict", checkpoint)

    if isinstance(state_dict, dict):
        print("\nModel parameter tensors:")
        for key, value in list(state_dict.items())[:15]:
            if isinstance(value, torch.Tensor):
                print(key, tuple(value.shape))


# Cell 8 — VAE Model Weights Inspection

state_dict = checkpoint["model"]

print("Number of parameter tensors:", len(state_dict))
print("\nModel architecture from parameter shapes:")
print("=" * 60)

for key, value in state_dict.items():
    if isinstance(value, torch.Tensor):
        print(f"{key:45} {tuple(value.shape)}")

print("\nTraining information:")
print("Epoch:", checkpoint["epoch"])
print("Step:", checkpoint["step"])
print("Extra:", checkpoint["extra"])


# Cell 9 — Clone Team Repository Securely

import os
import subprocess
from pathlib import Path
from kaggle_secrets import UserSecretsClient

REPO_URL = "https://github.com/magedsobhy143-a11y/cse474s-imagenet-vae.git"
REPO_DIR = Path("/kaggle/working/cse474s-imagenet-vae")

# Retrieve GitHub token from Kaggle Secrets
token = UserSecretsClient().get_secret("GITHUB_TOKEN")

# Create a temporary authentication helper
askpass_path = "/tmp/github_askpass.sh"

with open(askpass_path, "w") as f:
    f.write("""#!/bin/sh
case "$1" in
    *Username*) echo "x-access-token" ;;
    *Password*) echo "$GITHUB_TOKEN" ;;
esac
""")

os.chmod(askpass_path, 0o700)

# Prepare Git environment
env = os.environ.copy()
env["GITHUB_TOKEN"] = token
env["GIT_ASKPASS"] = askpass_path
env["GIT_TERMINAL_PROMPT"] = "0"

# Clone repository
result = subprocess.run(
    ["git", "clone", REPO_URL, str(REPO_DIR)],
    capture_output=True,
    text=True,
    env=env
)

print(result.stdout)
print(result.stderr)

if result.returncode != 0:
    raise RuntimeError("Repository cloning failed.")

print("Repository cloned successfully!")


# Cell 10 — Inspect Repository Structure

for root, dirs, files in os.walk(REPO_DIR):
    dirs[:] = [d for d in dirs if d not in [".git", "__pycache__"]]

    level = root.replace(str(REPO_DIR), "").count(os.sep)

    if level > 2:
        dirs[:] = []

    indent = "    " * level
    print(f"{indent}{Path(root).name}/")

    for file in files:
        print(f"{indent}    {file}")


# Cell 11 — Inspect Dataset Source Code

data_file = REPO_DIR / "src" / "data.py"

with open(data_file, "r") as f:
    print(f.read())


# Cell 12 — Inspect How the Dataset Was Built

subset_file = REPO_DIR / "src" / "build_subset.py"

with open(subset_file, "r") as f:
    print(f.read())


# Cell 13 — Class ID to Human-Readable Name Mapping

CLASS_MAPPING = {
    0: {"wnid": "n01735189", "name": "Garter snake"},
    1: {"wnid": "n02096585", "name": "Boston bull"},
    2: {"wnid": "n02097047", "name": "Miniature schnauzer"},
    3: {"wnid": "n02119789", "name": "Kit fox"},
    4: {"wnid": "n02128757", "name": "Snow leopard"},
    5: {"wnid": "n03538406", "name": "Horse cart"},
    6: {"wnid": "n04065272", "name": "Recreational vehicle"},
    7: {"wnid": "n04235860", "name": "Sleeping bag"},
    8: {"wnid": "n04501370", "name": "Turnstile"},
    9: {"wnid": "n12998815", "name": "Agaric"},
}

CLASS_NAMES = [
    CLASS_MAPPING[i]["name"]
    for i in range(NUM_CLASSES)
]

for class_id, info in CLASS_MAPPING.items():
    print(f"{class_id}: {info['name']} ({info['wnid']})")


# Cell 14 — Inspect VAE Architecture

vae_file = REPO_DIR / "src" / "vae.py"

with open(vae_file, "r") as f:
    print(f.read())


# Cell 15 — Inspect VAE Loading Utilities

vae_io_file = REPO_DIR / "src" / "vae_io.py"

with open(vae_io_file, "r") as f:
    print(f.read())


# Cell 16 — Load Pretrained VAE Checkpoint

import sys
import torch

sys.path.insert(0, str(REPO_DIR / "src"))

from vae import VAE

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load checkpoint
checkpoint = torch.load(
    VAE_CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=True
)

# Automatically detect latent dimension
state_dict = checkpoint["model"]

latent_dim = state_dict["encoder.fc_mu.weight"].shape[0]

# Reconstruct the exact original architecture
vae_model = VAE(latent=latent_dim)

# Load pretrained weights strictly
vae_model.load_state_dict(state_dict, strict=True)

# Move to GPU and freeze
vae_model = vae_model.to(device)
vae_model.eval()

for parameter in vae_model.parameters():
    parameter.requires_grad_(False)

print("VAE loaded successfully!")
print("Latent dimension:", latent_dim)
print("Device:", device)
print("Epoch:", checkpoint["epoch"])
print("Training steps:", checkpoint["step"])
print(
    "All parameters frozen:",
    all(not p.requires_grad for p in vae_model.parameters())
)


# Cell 17 — Load Dataset and Verify Class Distribution

data = np.load(ARCHIVE_PATH)

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

X_test = data["X_test"]
y_test = data["y_test"]

print("Dataset shapes:")
print("Train:", X_train.shape, y_train.shape)
print("Validation:", X_val.shape, y_val.shape)
print("Test:", X_test.shape, y_test.shape)

print("\nClass distribution:")

for split_name, labels in [
    ("Train", y_train),
    ("Validation", y_val),
    ("Test", y_test)
]:
    print(f"\n{split_name}:")

    counts = np.bincount(labels, minlength=NUM_CLASSES)

    for class_id, count in enumerate(counts):
        print(f"  {CLASS_NAMES[class_id]}: {count}")

    assert len(counts) == NUM_CLASSES
    assert np.all(counts > 0)

print("\nAll splits contain all 10 classes.")


# Cell 18 — Prepare GPU Datasets

from data import GPUData

train_data = GPUData(X_train, y_train, device=device)
val_data = GPUData(X_val, y_val, device=device)
test_data = GPUData(X_test, y_test, device=device)

print("GPU datasets created successfully.")

for name, dataset in [
    ("Train", train_data),
    ("Validation", val_data),
    ("Test", test_data)
]:
    print(f"{name}: {len(dataset)} images")
    print("  Image storage:", dataset.X.shape, dataset.X.dtype)
    print("  Label storage:", dataset.y.shape, dataset.y.dtype)

print("\nDevice:", train_data.X.device)


# Cell 19 — Extract Frozen VAE Latent Means

from vae_io import encode_means

# Extract features from TRAIN and VALIDATION only
train_mu, train_labels = encode_means(
    vae_model, train_data, bs=500
)

val_mu, val_labels = encode_means(
    vae_model, val_data, bs=500
)

print("Latent extraction completed.")

print("\nTRAIN:")
print("Features:", train_mu.shape)
print("Labels:", train_labels.shape)

print("\nVALIDATION:")
print("Features:", val_mu.shape)
print("Labels:", val_labels.shape)

print("\nFeature checks:")
print("Train features finite:", torch.isfinite(train_mu).all().item())
print("Validation features finite:", torch.isfinite(val_mu).all().item())

print(
    "Train labels match original:",
    torch.equal(train_labels, train_data.y)
)

print(
    "Validation labels match original:",
    torch.equal(val_labels, val_data.y)
)


# Cell 20 — Inspect Existing 10% Training Indices

subset_path = REPO_DIR / "results" / "splits" / "train_10pct_idx.npy"

if subset_path.exists():
    existing_10pct_idx = np.load(subset_path)

    print("Existing 10% subset found.")
    print("Number of indices:", len(existing_10pct_idx))
    print("Unique indices:", len(np.unique(existing_10pct_idx)))
    print("Minimum index:", existing_10pct_idx.min())
    print("Maximum index:", existing_10pct_idx.max())

    subset_labels = y_train[existing_10pct_idx]
    counts = np.bincount(subset_labels, minlength=NUM_CLASSES)

    print("\nClass distribution:")
    for class_id, count in enumerate(counts):
        print(f"{CLASS_NAMES[class_id]}: {count}")

else:
    print("No existing 10% subset found.")


# Cell 21 — Validate and Lock 10% Subset

import hashlib

assert len(existing_10pct_idx) == int(0.10 * len(X_train))
assert len(np.unique(existing_10pct_idx)) == len(existing_10pct_idx)
assert existing_10pct_idx.min() >= 0
assert existing_10pct_idx.max() < len(X_train)

subset_labels = y_train[existing_10pct_idx]

counts = np.bincount(subset_labels, minlength=NUM_CLASSES)

assert np.all(counts == 117)

# Keep a fixed copy for all future experiments
train_10pct_idx = existing_10pct_idx.copy()

# Fingerprint the exact subset
subset_hash = hashlib.sha256(
    train_10pct_idx.tobytes()
).hexdigest()

print("10% subset validated successfully.")
print("Subset size:", len(train_10pct_idx))
print("Samples per class:", counts[0])
print("SHA-256:", subset_hash)


# Cell 22 — Inspect Common Utilities

common_file = REPO_DIR / "src" / "common.py"

with open(common_file, "r") as f:
    print(f.read())


# Cell 23 — Inspect Original VAE Training Pipeline

train_file = REPO_DIR / "src" / "train_vae.py"

with open(train_file, "r") as f:
    print(f.read())


# Cell 24 — Audit Latent Feature Distribution

latent_variances = train_mu.var(dim=0)
latent_means = train_mu.mean(dim=0)

active_dimensions = (latent_variances > 0.01).sum().item()

print("LATENT FEATURE AUDIT")
print("=" * 40)

print("Latent dimensions:", train_mu.shape[1])
print("Active dimensions:", active_dimensions)
print("Inactive dimensions:", 256 - active_dimensions)

print("\nFeature statistics:")
print("Mean of latent means:", latent_means.mean().item())
print("Mean of latent variances:", latent_variances.mean().item())
print("Minimum variance:", latent_variances.min().item())
print("Maximum variance:", latent_variances.max().item())

print("\nAll variances finite:",
      torch.isfinite(latent_variances).all().item())


# Cell 25 — Define Linear Probe

import torch.nn as nn

class LinearProbe(nn.Module):

    def __init__(self, latent_dim, num_classes):
        super().__init__()

        self.classifier = nn.Linear(latent_dim, num_classes)

    def forward(self, x):
        return self.classifier(x)


linear_probe = LinearProbe(
    latent_dim=latent_dim,
    num_classes=NUM_CLASSES
).to(device)

num_parameters = sum(
    p.numel()
    for p in linear_probe.parameters()
    if p.requires_grad
)

print("Linear Probe created successfully.")
print("Input dimensions:", latent_dim)
print("Output classes:", NUM_CLASSES)
print("Trainable parameters:", num_parameters)

assert num_parameters == 2570


# Cell 26 — Classification Evaluation

from sklearn.metrics import accuracy_score, f1_score
import torch.nn.functional as F

@torch.no_grad()
def evaluate_classifier(model, features, labels, batch_size=512):
    model.eval()

    all_logits = []
    total_loss = 0.0
    total_samples = 0

    for start in range(0, len(features), batch_size):
        end = start + batch_size

        x = features[start:end]
        y = labels[start:end]

        logits = model(x)

        loss = F.cross_entropy(logits, y)

        total_loss += loss.item() * len(y)
        total_samples += len(y)

        all_logits.append(logits)

    logits = torch.cat(all_logits)
    predictions = logits.argmax(dim=1)

    accuracy = accuracy_score(
        labels.cpu().numpy(),
        predictions.cpu().numpy()
    )

    macro_f1 = f1_score(
        labels.cpu().numpy(),
        predictions.cpu().numpy(),
        average="macro"
    )

    return {
        "loss": total_loss / total_samples,
        "accuracy": accuracy,
        "macro_f1": macro_f1
    }


# Cell 27 — Linear Probe Training Configuration

SEED = 42

LINEAR_PROBE_CONFIG = {
    "batch_size": 256,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "max_steps": 2000,
    "eval_every": 100,
    "patience": 10,
    "min_delta": 1e-4
}

print("Training configuration:")
for key, value in LINEAR_PROBE_CONFIG.items():
    print(f"{key}: {value}")


# Cell 28 — Feature Classifier Training Function

import time
import copy
import torch
import torch.nn.functional as F

def train_feature_classifier(
    model,
    train_features,
    train_labels,
    val_features,
    val_labels,
    config,
    seed=42
):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"]
    )

    batch_size = config["batch_size"]
    max_steps = config["max_steps"]

    best_val_loss = float("inf")
    best_state = None
    best_step = 0
    patience_counter = 0
    step = 0

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()

    model.train()

    while step < max_steps:

        indices = torch.randperm(
            len(train_features),
            device=train_features.device
        )

        for start in range(0, len(indices), batch_size):

            batch_indices = indices[start:start + batch_size]

            x = train_features[batch_indices]
            y = train_labels[batch_indices]

            optimizer.zero_grad(set_to_none=True)

            logits = model(x)
            loss = F.cross_entropy(logits, y)

            loss.backward()
            optimizer.step()

            step += 1

            if step % config["eval_every"] == 0 or step == max_steps:

                val_metrics = evaluate_classifier(
                    model, val_features, val_labels
                )

                if val_metrics["loss"] < best_val_loss - config["min_delta"]:

                    best_val_loss = val_metrics["loss"]
                    best_state = copy.deepcopy(model.state_dict())
                    best_step = step
                    patience_counter = 0

                else:
                    patience_counter += 1

                if patience_counter >= config["patience"]:
                    break

            if step >= max_steps:
                break

        if patience_counter >= config["patience"] or step >= max_steps:
            break

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    training_time = time.perf_counter() - start_time

    if best_state is not None:
        model.load_state_dict(best_state)

    peak_allocated = (
        torch.cuda.max_memory_allocated() / (1024 ** 2)
        if torch.cuda.is_available() else 0
    )

    peak_reserved = (
        torch.cuda.max_memory_reserved() / (1024 ** 2)
        if torch.cuda.is_available() else 0
    )

    return {
        "model": model,
        "best_step": best_step,
        "steps_completed": step,
        "best_val_loss": best_val_loss,
        "training_time_s": training_time,
        "peak_gpu_allocated_mb": peak_allocated,
        "peak_gpu_reserved_mb": peak_reserved
    }


# Cell 29 — Prepare Linear Probe Experiment

from copy import deepcopy

linear_probe = LinearProbe(
    latent_dim=latent_dim,
    num_classes=NUM_CLASSES
).to(device)

# Keep an untouched copy of the initial weights
linear_probe_initial_state = deepcopy(linear_probe.state_dict())

print("Experiment prepared.")
print("Model:", linear_probe.__class__.__name__)
print("Training samples:", len(train_mu))
print("Validation samples:", len(val_mu))
print("Input shape:", tuple(train_mu.shape))
print("Device:", next(linear_probe.parameters()).device)





# Cell 30 — Linear Probe Hyperparameter Trials

import pandas as pd
from copy import deepcopy

LINEAR_PROBE_TRIALS = [
    {"learning_rate": 1e-2, "weight_decay": 1e-4},
    {"learning_rate": 1e-3, "weight_decay": 1e-4},
    {"learning_rate": 1e-4, "weight_decay": 1e-4},
    {"learning_rate": 1e-3, "weight_decay": 1e-3},
]

linear_probe_results = []

for trial_number, hyperparams in enumerate(LINEAR_PROBE_TRIALS, start=1):

    config = {**LINEAR_PROBE_CONFIG, **hyperparams}

    model = LinearProbe(latent_dim, NUM_CLASSES).to(device)
    model.load_state_dict(deepcopy(linear_probe_initial_state))

    result = train_feature_classifier(
        model=model,
        train_features=train_mu,
        train_labels=train_labels,
        val_features=val_mu,
        val_labels=val_labels,
        config=config,
        seed=SEED
    )

    metrics = evaluate_classifier(
        result["model"], val_mu, val_labels
    )

    trial_record = {
        "trial": trial_number,
        **hyperparams,
        "best_step": result["best_step"],
        "steps_completed": result["steps_completed"],
        "val_loss": metrics["loss"],
        "val_accuracy": metrics["accuracy"],
        "val_macro_f1": metrics["macro_f1"],
        "training_time_s": result["training_time_s"],
        "peak_gpu_allocated_mb": result["peak_gpu_allocated_mb"],
        "peak_gpu_reserved_mb": result["peak_gpu_reserved_mb"],
        "status": "completed"
    }

    linear_probe_results.append(trial_record)

    print(f"Trial {trial_number}/4 completed.")

linear_probe_results_df = pd.DataFrame(linear_probe_results)

linear_probe_results_df = linear_probe_results_df.sort_values(
    "val_macro_f1", ascending=False
).reset_index(drop=True)

display(linear_probe_results_df)





# Cell 31 — Select Best Linear Probe Configuration

best_linear_trial = (
    linear_probe_results_df
    .sort_values("val_macro_f1", ascending=False)
    .iloc[0]
)

BEST_LINEAR_CONFIG = {
    **LINEAR_PROBE_CONFIG,
    "learning_rate": float(best_linear_trial["learning_rate"]),
    "weight_decay": float(best_linear_trial["weight_decay"])
}

print("Best Linear Probe Configuration:")
for key, value in BEST_LINEAR_CONFIG.items():
    print(f"{key}: {value}")

print("\nBest Validation Macro-F1:", best_linear_trial["val_macro_f1"])





# Cell 32 — Save Linear Probe Trial Results

RESULTS_DIR = REPO_DIR / "results" / "classification"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

linear_probe_results_path = (
    RESULTS_DIR / "linear_probe_trials.csv"
)

linear_probe_results_df.to_csv(
    linear_probe_results_path,
    index=False
)

print("Trial results saved successfully.")
print("Path:", linear_probe_results_path)
print("Number of recorded trials:", len(linear_probe_results_df))


# Cell 33 — Define MLP Probe

class MLPProbe(nn.Module):

    def __init__(self, latent_dim, hidden_dim, num_classes):
        super().__init__()

        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        return self.classifier(x)


HIDDEN_DIM = 128

mlp_probe = MLPProbe(
    latent_dim=latent_dim,
    hidden_dim=HIDDEN_DIM,
    num_classes=NUM_CLASSES
).to(device)

mlp_parameters = sum(
    p.numel()
    for p in mlp_probe.parameters()
    if p.requires_grad
)

print("MLP Probe created successfully.")
print("Input dimensions:", latent_dim)
print("Hidden dimensions:", HIDDEN_DIM)
print("Output classes:", NUM_CLASSES)
print("Trainable parameters:", mlp_parameters)


# Cell 34 — MLP Probe Hyperparameter Trials

MLP_PROBE_TRIALS = [
    {"learning_rate": 1e-2, "weight_decay": 1e-4},
    {"learning_rate": 1e-3, "weight_decay": 1e-4},
    {"learning_rate": 1e-4, "weight_decay": 1e-4},
    {"learning_rate": 1e-3, "weight_decay": 1e-3},
]

MLP_PROBE_CONFIG = {
    **LINEAR_PROBE_CONFIG,
    "batch_size": 256,
    "max_steps": 2000,
    "eval_every": 100,
    "patience": 10,
    "min_delta": 1e-4
}

print("MLP Probe configuration prepared.")
print("Hidden dimension:", HIDDEN_DIM)
print("Number of trials:", len(MLP_PROBE_TRIALS))
print("Maximum allowed trials: 8")





# Cell 35 — MLP Probe Hyperparameter Trials

from copy import deepcopy
import pandas as pd

# Create one common initialization for all trials
mlp_initial_model = MLPProbe(
    latent_dim, HIDDEN_DIM, NUM_CLASSES
).to(device)

mlp_initial_state = deepcopy(mlp_initial_model.state_dict())

mlp_probe_results = []

for trial_number, hyperparams in enumerate(MLP_PROBE_TRIALS, start=1):

    config = {**MLP_PROBE_CONFIG, **hyperparams}

    model = MLPProbe(
        latent_dim, HIDDEN_DIM, NUM_CLASSES
    ).to(device)

    model.load_state_dict(deepcopy(mlp_initial_state))

    result = train_feature_classifier(
        model=model,
        train_features=train_mu,
        train_labels=train_labels,
        val_features=val_mu,
        val_labels=val_labels,
        config=config,
        seed=SEED
    )

    metrics = evaluate_classifier(
        result["model"], val_mu, val_labels
    )

    trial_record = {
        "trial": trial_number,
        "hidden_dim": HIDDEN_DIM,
        **hyperparams,
        "best_step": result["best_step"],
        "steps_completed": result["steps_completed"],
        "val_loss": metrics["loss"],
        "val_accuracy": metrics["accuracy"],
        "val_macro_f1": metrics["macro_f1"],
        "training_time_s": result["training_time_s"],
        "peak_gpu_allocated_mb": result["peak_gpu_allocated_mb"],
        "peak_gpu_reserved_mb": result["peak_gpu_reserved_mb"],
        "status": "completed"
    }

    mlp_probe_results.append(trial_record)

    print(f"MLP Trial {trial_number}/4 completed.")

mlp_probe_results_df = pd.DataFrame(mlp_probe_results)

mlp_probe_results_df = mlp_probe_results_df.sort_values(
    "val_macro_f1", ascending=False
).reset_index(drop=True)

display(mlp_probe_results_df)





# Cell 36 — Save and Select Best MLP Trial

mlp_results_path = RESULTS_DIR / "mlp_probe_trials.csv"

mlp_probe_results_df.to_csv(
    mlp_results_path,
    index=False
)

best_mlp_trial = mlp_probe_results_df.iloc[0]

BEST_MLP_CONFIG = {
    **MLP_PROBE_CONFIG,
    "learning_rate": float(best_mlp_trial["learning_rate"]),
    "weight_decay": float(best_mlp_trial["weight_decay"])
}

print("MLP results saved:", mlp_results_path)
print("\nBest MLP configuration:")

for key, value in BEST_MLP_CONFIG.items():
    print(f"{key}: {value}")

print("\nBest Validation Macro-F1:", best_mlp_trial["val_macro_f1"])


# Cell 37 — Fine-tuned VAE Encoder Classifier

class FineTunedClassifier(nn.Module):

    def __init__(self, pretrained_vae, num_classes):
        super().__init__()

        self.encoder = pretrained_vae.encoder

        self.classifier = nn.Linear(
            self.encoder.fc_mu.out_features,
            num_classes
        )

    def forward(self, x):
        mu, logvar = self.encoder(x)
        return self.classifier(mu)


finetuned_model = FineTunedClassifier(
    pretrained_vae=vae_model,
    num_classes=NUM_CLASSES
).to(device)

# Count trainable parameters
finetuned_parameters = sum(
    p.numel()
    for p in finetuned_model.parameters()
    if p.requires_grad
)

print("Fine-tuned classifier created.")
print("Trainable parameters:", finetuned_parameters)
print("Encoder output dimensions:", latent_dim)
print("Number of classes:", NUM_CLASSES)

print(
    "Trainable encoder parameters:",
    sum(p.numel() for p in finetuned_model.encoder.parameters())
)


# Cell 38 — Unfreeze VAE Encoder for Fine-tuning

for parameter in finetuned_model.encoder.parameters():
    parameter.requires_grad_(True)

finetuned_parameters = sum(
    p.numel()
    for p in finetuned_model.parameters()
    if p.requires_grad
)

trainable_encoder_parameters = sum(
    p.numel()
    for p in finetuned_model.encoder.parameters()
    if p.requires_grad
)

trainable_head_parameters = sum(
    p.numel()
    for p in finetuned_model.classifier.parameters()
    if p.requires_grad
)

print("Encoder successfully unfrozen.")
print("Trainable encoder parameters:", trainable_encoder_parameters)
print("Trainable classifier parameters:", trainable_head_parameters)
print("Total trainable parameters:", finetuned_parameters)

assert trainable_encoder_parameters == 2788768
assert trainable_head_parameters == 2570
assert finetuned_parameters == 2791338


# Cell 39 — Create Fine-tuned Model from Original VAE Checkpoint

def create_finetuned_model():
    # Create a fresh VAE with the original architecture
    fresh_vae = VAE(latent=latent_dim)

    # Load the original pretrained weights
    fresh_vae.load_state_dict(state_dict, strict=True)

    # Attach the classification head
    model = FineTunedClassifier(
        pretrained_vae=fresh_vae,
        num_classes=NUM_CLASSES
    )

    # Explicitly make the entire model trainable
    for parameter in model.parameters():
        parameter.requires_grad_(True)

    return model.to(device)


# Create an independent model
finetuned_model = create_finetuned_model()

# Verify that its encoder starts from the original checkpoint
original_weight = state_dict["encoder.fc_mu.weight"]
new_weight = finetuned_model.encoder.fc_mu.weight.detach().cpu()

print("Independent model created:", finetuned_model.encoder is not vae_model.encoder)
print("Encoder weights match original checkpoint:",
      torch.equal(original_weight, new_weight))
print("Trainable parameters:",
      sum(p.numel() for p in finetuned_model.parameters() if p.requires_grad))


# Cell 40 — Image Augmentation

def augment_images(images):
    """
    Apply random horizontal flipping to a batch of images.

    Input:
        images: float tensor [B, 3, 64, 64], values in [0, 1]

    Output:
        Augmented images with the same shape and range.
    """

    images = images.clone()

    # Generate one random flip decision per image
    flip_mask = torch.rand(
        images.size(0),
        device=images.device
    ) < 0.5

    # Flip selected images horizontally
    images[flip_mask] = torch.flip(
        images[flip_mask],
        dims=[3]
    )

    return images


# Test the augmentation
sample_images = train_data.X[:8].float().div(255.0)
augmented_images = augment_images(sample_images)

print("Original shape:", sample_images.shape)
print("Augmented shape:", augmented_images.shape)
print("Original range:",
      (sample_images.min().item(), sample_images.max().item()))
print("Augmented range:",
      (augmented_images.min().item(), augmented_images.max().item()))
print("Augmentation preserves shape:",
      sample_images.shape == augmented_images.shape)


# Cell 41 — Shared Image Classifier Training Configuration

IMAGE_TRAIN_CONFIG = {
    "batch_size": 64,
    "learning_rate": 1e-4,
    "weight_decay": 1e-4,
    "max_steps": 2000,
    "eval_every": 100,
    "patience": 10,
    "min_delta": 1e-4
}

# Fixed seeds for reproducibility
EXPERIMENT_SEEDS = [42, 123, 2026]

# Hyperparameter trials for fine-tuning
FINETUNED_TRIALS = [
    {"learning_rate": 1e-3, "weight_decay": 1e-4},
    {"learning_rate": 1e-4, "weight_decay": 1e-4},
    {"learning_rate": 1e-4, "weight_decay": 1e-3},
    {"learning_rate": 5e-5, "weight_decay": 1e-4}
]

print("Shared training configuration:")
for key, value in IMAGE_TRAIN_CONFIG.items():
    print(f"{key}: {value}")

print("\nNumber of fine-tuning trials:", len(FINETUNED_TRIALS))
print("Maximum allowed trials per model: 8")
print("Seeds for 10% label experiments:", EXPERIMENT_SEEDS)
print("Training device:", device)


# Cell 42 — Image Classifier Training Engine

import time
import copy
import numpy as np
from sklearn.metrics import accuracy_score, f1_score


@torch.no_grad()
def evaluate_image_classifier(model, dataset, batch_size=128):
    model.eval()

    all_predictions = []
    all_labels = []
    total_loss = 0.0
    total_samples = 0

    for start in range(0, len(dataset), batch_size):
        end = min(start + batch_size, len(dataset))

        images = dataset.X[start:end].float().div(255.0)
        labels = dataset.y[start:end]

        logits = model(images)
        loss = F.cross_entropy(logits, labels)

        total_loss += loss.item() * len(labels)
        total_samples += len(labels)

        all_predictions.extend(logits.argmax(dim=1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return {
        "loss": total_loss / total_samples,
        "accuracy": accuracy_score(all_labels, all_predictions),
        "macro_f1": f1_score(
            all_labels,
            all_predictions,
            average="macro"
        )
    }


def train_image_classifier(
    model,
    train_dataset,
    val_dataset,
    config,
    seed=42,
    train_indices=None
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    if train_indices is None:
        train_indices = torch.arange(
            len(train_dataset),
            device=device
        )
    else:
        train_indices = torch.as_tensor(
            train_indices,
            dtype=torch.long,
            device=device
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"]
    )

    best_val_loss = float("inf")
    best_state = None
    best_step = 0
    patience_counter = 0
    steps_completed = 0

    start_time = time.perf_counter()

    while steps_completed < config["max_steps"]:

        model.train()

        shuffled_indices = train_indices[
            torch.randperm(len(train_indices), device=device)
        ]

        for start in range(
            0,
            len(shuffled_indices),
            config["batch_size"]
        ):
            batch_indices = shuffled_indices[
                start:start + config["batch_size"]
            ]

            images = (
                train_dataset.X[batch_indices]
                .float()
                .div(255.0)
            )
            labels = train_dataset.y[batch_indices]

            images = augment_images(images)

            optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = F.cross_entropy(logits, labels)

            loss.backward()
            optimizer.step()

            steps_completed += 1

            if (
                steps_completed % config["eval_every"] == 0
                or steps_completed == config["max_steps"]
            ):
                val_metrics = evaluate_image_classifier(
                    model,
                    val_dataset
                )

                if val_metrics["loss"] < (
                    best_val_loss - config["min_delta"]
                ):
                    best_val_loss = val_metrics["loss"]
                    best_state = copy.deepcopy(model.state_dict())
                    best_step = steps_completed
                    patience_counter = 0
                else:
                    patience_counter += 1

                if patience_counter >= config["patience"]:
                    break

            if steps_completed >= config["max_steps"]:
                break

        if (
            patience_counter >= config["patience"]
            or steps_completed >= config["max_steps"]
        ):
            break

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    training_time = time.perf_counter() - start_time

    if best_state is not None:
        model.load_state_dict(best_state)

    peak_allocated = (
        torch.cuda.max_memory_allocated() / (1024 ** 2)
        if torch.cuda.is_available() else 0
    )

    peak_reserved = (
        torch.cuda.max_memory_reserved() / (1024 ** 2)
        if torch.cuda.is_available() else 0
    )

    return {
        "model": model,
        "best_step": best_step,
        "steps_completed": steps_completed,
        "best_val_loss": best_val_loss,
        "training_time_s": training_time,
        "peak_gpu_allocated_mb": peak_allocated,
        "peak_gpu_reserved_mb": peak_reserved
    }


print("Image classifier training engine defined successfully.")





# Cell 43 — Fine-tuned Encoder: Hyperparameter Search

import json
import subprocess
import pandas as pd
from pathlib import Path

FINETUNED_DIR = RESULTS_DIR / "finetuned_encoder"
CHECKPOINT_DIR = FINETUNED_DIR / "checkpoints"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

# Experiment metadata
try:
    git_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_DIR,
        text=True
    ).strip()
except Exception:
    git_commit = "unknown"

gpu_name = (
    torch.cuda.get_device_name(0)
    if torch.cuda.is_available()
    else "CPU"
)

finetuned_records = []

for trial_number, hyperparams in enumerate(FINETUNED_TRIALS, start=1):

    seed = 42

    config = {
        **IMAGE_TRAIN_CONFIG,
        **hyperparams
    }

    print(f"\n{'='*55}")
    print(f"Fine-tuning Trial {trial_number}/{len(FINETUNED_TRIALS)}")
    print(f"Configuration: {hyperparams}")
    print(f"{'='*55}")

    try:
        # Ensure identical classifier-head initialization
        torch.manual_seed(seed)
        np.random.seed(seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        model = create_finetuned_model()

        result = train_image_classifier(
            model=model,
            train_dataset=train_data,
            val_dataset=val_data,
            config=config,
            seed=seed
        )

        final_metrics = evaluate_image_classifier(
            result["model"],
            val_data
        )

        checkpoint_path = (
            CHECKPOINT_DIR / f"trial_{trial_number}.pt"
        )

        torch.save(
            {
                "model_state_dict": result["model"].state_dict(),
                "config": config,
                "seed": seed,
                "trial": trial_number,
                "git_commit": git_commit
            },
            checkpoint_path
        )

        record = {
            "trial": trial_number,
            "seed": seed,
            "learning_rate": hyperparams["learning_rate"],
            "weight_decay": hyperparams["weight_decay"],
            "batch_size": config["batch_size"],
            "max_steps": config["max_steps"],
            "best_step": result["best_step"],
            "steps_completed": result["steps_completed"],
            "val_loss": final_metrics["loss"],
            "val_accuracy": final_metrics["accuracy"],
            "val_macro_f1": final_metrics["macro_f1"],
            "training_time_s": result["training_time_s"],
            "peak_gpu_allocated_mb": result["peak_gpu_allocated_mb"],
            "peak_gpu_reserved_mb": result["peak_gpu_reserved_mb"],
            "gpu": gpu_name,
            "git_commit": git_commit,
            "checkpoint_path": str(checkpoint_path),
            "status": "completed"
        }

    except Exception as error:
        record = {
            "trial": trial_number,
            "seed": seed,
            "learning_rate": hyperparams["learning_rate"],
            "weight_decay": hyperparams["weight_decay"],
            "gpu": gpu_name,
            "git_commit": git_commit,
            "status": "failed",
            "error": str(error)
        }

        print("Trial failed:", error)

    finetuned_records.append(record)

    # Save after every trial, including failed trials
    results_path = FINETUNED_DIR / "trials.csv"

    pd.DataFrame(finetuned_records).to_csv(
        results_path,
        index=False
    )

    print("Status:", record["status"])

    if record["status"] == "completed":
        print(f"Validation Accuracy: {record['val_accuracy']:.4f}")
        print(f"Validation Macro-F1: {record['val_macro_f1']:.4f}")
        print(f"Training Time: {record['training_time_s']:.2f}s")

print("\nAll trials processed.")
print("Results saved to:", results_path)

display(
    pd.DataFrame(finetuned_records)
    .sort_values("val_macro_f1", ascending=False)
)


# Cell 44 — Select Best Fine-tuned Trial

finetuned_results_path = (
    RESULTS_DIR / "finetuned_encoder" / "trials.csv"
)

finetuned_results_df = pd.read_csv(finetuned_results_path)

print("Trial statuses:")
print(finetuned_results_df["status"].value_counts(dropna=False))

completed_trials = finetuned_results_df[
    finetuned_results_df["status"] == "completed"
].copy()

assert len(completed_trials) > 0, "No completed trials found."

best_finetuned_trial = (
    completed_trials
    .sort_values("val_macro_f1", ascending=False)
    .iloc[0]
)

BEST_FINETUNED_CONFIG = {
    **IMAGE_TRAIN_CONFIG,
    "learning_rate": float(best_finetuned_trial["learning_rate"]),
    "weight_decay": float(best_finetuned_trial["weight_decay"])
}

print("\nBest Fine-tuned Trial:", int(best_finetuned_trial["trial"]))
print("Best Validation Macro-F1:", best_finetuned_trial["val_macro_f1"])

print("\nSelected configuration:")
for key, value in BEST_FINETUNED_CONFIG.items():
    print(f"{key}: {value}")


# Cell 45 — Inspect Encoder Architecture

import inspect

encoder_class = type(vae_model.encoder)

print("Encoder class:", encoder_class.__name__)
print("Constructor:", inspect.signature(encoder_class))

print("\nEncoder architecture:")
print(vae_model.encoder)

print("\nEncoder parameters:",
      sum(p.numel() for p in vae_model.encoder.parameters()))

print("\nLatent dimension:", latent_dim)


# Cell 46 — Supervised Baseline Classifier

from vae import Encoder

class SupervisedBaseline(nn.Module):

    def __init__(self, latent_dim, num_classes):
        super().__init__()

        # Randomly initialized encoder
        self.encoder = Encoder(latent=latent_dim)

        # Classification head
        self.classifier = nn.Linear(latent_dim, num_classes)

    def forward(self, x):
        mu, logvar = self.encoder(x)
        return self.classifier(mu)


# Create baseline model
baseline_model = SupervisedBaseline(
    latent_dim=latent_dim,
    num_classes=NUM_CLASSES
).to(device)

# Count parameters
baseline_parameters = sum(
    p.numel()
    for p in baseline_model.parameters()
    if p.requires_grad
)

print("Supervised Baseline created.")
print("Encoder parameters:",
      sum(p.numel() for p in baseline_model.encoder.parameters()))
print("Classifier parameters:",
      sum(p.numel() for p in baseline_model.classifier.parameters()))
print("Total trainable parameters:", baseline_parameters)

# Verify that the encoder is NOT initialized from VAE weights
print(
    "Encoder weights match pretrained VAE:",
    torch.equal(
        baseline_model.encoder.fc_mu.weight.detach().cpu(),
        state_dict["encoder.fc_mu.weight"]
    )
)


# Cell 47 — Supervised Baseline Hyperparameter Trials

BASELINE_TRIALS = [
    {"learning_rate": 1e-3, "weight_decay": 1e-4},
    {"learning_rate": 1e-4, "weight_decay": 1e-4},
    {"learning_rate": 1e-4, "weight_decay": 1e-3},
    {"learning_rate": 5e-5, "weight_decay": 1e-4}
]

BASELINE_DIR = RESULTS_DIR / "supervised_baseline"
BASELINE_CHECKPOINT_DIR = BASELINE_DIR / "checkpoints"

BASELINE_CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

print("Number of baseline trials:", len(BASELINE_TRIALS))

for i, trial in enumerate(BASELINE_TRIALS, start=1):
    print(f"Trial {i}: {trial}")

print("\nShared training configuration:")
for key, value in IMAGE_TRAIN_CONFIG.items():
    print(f"{key}: {value}")





# Cell 48 — Supervised Baseline: Hyperparameter Search

baseline_records = []

try:
    git_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_DIR,
        text=True
    ).strip()
except Exception:
    git_commit = "unknown"

for trial_number, hyperparams in enumerate(BASELINE_TRIALS, start=1):

    seed = 42

    config = {
        **IMAGE_TRAIN_CONFIG,
        **hyperparams
    }

    print(f"\n{'='*55}")
    print(f"Supervised Baseline Trial {trial_number}/4")
    print(f"Configuration: {hyperparams}")
    print(f"{'='*55}")

    try:
        # Same initialization seed for reproducibility
        torch.manual_seed(seed)
        np.random.seed(seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        model = SupervisedBaseline(
            latent_dim=latent_dim,
            num_classes=NUM_CLASSES
        ).to(device)

        result = train_image_classifier(
            model=model,
            train_dataset=train_data,
            val_dataset=val_data,
            config=config,
            seed=seed
        )

        metrics = evaluate_image_classifier(
            result["model"],
            val_data
        )

        checkpoint_path = (
            BASELINE_CHECKPOINT_DIR /
            f"trial_{trial_number}.pt"
        )

        torch.save({
            "model_state_dict": result["model"].state_dict(),
            "config": config,
            "seed": seed,
            "trial": trial_number,
            "git_commit": git_commit
        }, checkpoint_path)

        record = {
            "trial": trial_number,
            "seed": seed,
            "learning_rate": hyperparams["learning_rate"],
            "weight_decay": hyperparams["weight_decay"],
            "batch_size": config["batch_size"],
            "max_steps": config["max_steps"],
            "best_step": result["best_step"],
            "steps_completed": result["steps_completed"],
            "val_loss": metrics["loss"],
            "val_accuracy": metrics["accuracy"],
            "val_macro_f1": metrics["macro_f1"],
            "training_time_s": result["training_time_s"],
            "peak_gpu_allocated_mb": result["peak_gpu_allocated_mb"],
            "peak_gpu_reserved_mb": result["peak_gpu_reserved_mb"],
            "gpu": gpu_name,
            "git_commit": git_commit,
            "checkpoint_path": str(checkpoint_path),
            "status": "completed"
        }

    except Exception as error:
        record = {
            "trial": trial_number,
            "seed": seed,
            "learning_rate": hyperparams["learning_rate"],
            "weight_decay": hyperparams["weight_decay"],
            "gpu": gpu_name,
            "git_commit": git_commit,
            "status": "failed",
            "error": str(error)
        }

        print("Trial failed:", error)

    baseline_records.append(record)

    # Save audit results immediately after each trial
    baseline_results_path = BASELINE_DIR / "trials.csv"

    pd.DataFrame(baseline_records).to_csv(
        baseline_results_path,
        index=False
    )

    print("Status:", record["status"])

    if record["status"] == "completed":
        print(f"Validation Accuracy: {record['val_accuracy']:.4f}")
        print(f"Validation Macro-F1: {record['val_macro_f1']:.4f}")
        print(f"Training Time: {record['training_time_s']:.2f}s")

print("\nAll baseline trials processed.")
print("Results saved:", baseline_results_path)

display(
    pd.DataFrame(baseline_records)
    .sort_values("val_macro_f1", ascending=False)
)


# Cell 49 — Inspect Classification Result Files

CLASSIFICATION_DIR = RESULTS_DIR / "classification"

csv_files = sorted(CLASSIFICATION_DIR.rglob("*.csv"))

print(f"Found {len(csv_files)} CSV files:\n")

for file_path in csv_files:
    print("=" * 80)
    print(f"FILE: {file_path.relative_to(RESULTS_DIR)}")

    df = pd.read_csv(file_path)

    print(f"Rows: {len(df)}")
    print(f"Columns: {df.columns.tolist()}")
    display(df)


# Cell 50 — Verify Results Directory

print("REPO_DIR:", REPO_DIR)
print("REPO_DIR exists:", REPO_DIR.exists())

print("\nRESULTS_DIR:", RESULTS_DIR)
print("RESULTS_DIR exists:", RESULTS_DIR.exists())

print("\nClassification directory:", CLASSIFICATION_DIR)
print("Classification directory exists:", CLASSIFICATION_DIR.exists())

if RESULTS_DIR.exists():
    print("\nContents of RESULTS_DIR:")
    for item in RESULTS_DIR.iterdir():
        print(item.name, "—", "Directory" if item.is_dir() else "File")


# Cell 51 — Load Existing Classification Results

CLASSIFICATION_DIR = RESULTS_DIR

result_files = {
    "Linear Probe": CLASSIFICATION_DIR / "linear_probe_trials.csv",
    "MLP Probe": CLASSIFICATION_DIR / "mlp_probe_trials.csv",
    "Fine-tuned Encoder": CLASSIFICATION_DIR / "finetuned_encoder" / "trials.csv",
    "Supervised Baseline": CLASSIFICATION_DIR / "supervised_baseline" / "trials.csv",
}

for model_name, file_path in result_files.items():
    print(f"\n{'='*60}")
    print(model_name)
    print("Path:", file_path)
    print("Exists:", file_path.exists())

    if file_path.exists():
        df = pd.read_csv(file_path)
        print("Number of trials:", len(df))
        display(df)


# Cell 52 — Best Validation Trial per Model

best_trials = {}

for model_name, file_path in result_files.items():
    df = pd.read_csv(file_path)

    # Keep only successful trials
    df = df[df["status"] == "completed"].copy()

    best_trial = df.loc[df["val_macro_f1"].idxmax()]
    best_trials[model_name] = best_trial

    print(f"\n{'='*60}")
    print(model_name)
    display(best_trial.to_frame(name="Value"))


# Cell 53 — Count Parameters for Existing Classifiers

models_to_check = {
    "Linear Probe": linear_probe,
    "MLP Probe": mlp_probe,
    "Fine-tuned Encoder": create_finetuned_model(),
    "Supervised Baseline": SupervisedBaseline(
        latent_dim=latent_dim,
        num_classes=NUM_CLASSES
    ).to(device)
}

parameter_counts = {}

for name, model in models_to_check.items():
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    parameter_counts[name] = total

    print(f"{name}:")
    print(f"  Total parameters: {total:,}")
    print(f"  Trainable parameters: {trainable:,}")


# Cell 54 — Check Torchvision and ResNet-18

import torchvision
from torchvision.models import resnet18, ResNet18_Weights

print("Torchvision version:", torchvision.__version__)

weights = ResNet18_Weights.DEFAULT
resnet_model = resnet18(weights=weights)

print("\nResNet-18 loaded successfully.")
print("Pretrained weights:", weights)
print("Original classifier:", resnet_model.fc)
print(
    "Total parameters:",
    sum(p.numel() for p in resnet_model.parameters())
)


# Cell 55 — Configure ImageNet-Pretrained ResNet-18

import torch.nn as nn

resnet_model = resnet18(weights=ResNet18_Weights.DEFAULT)

# Replace the original 1000-class classification head
resnet_model.fc = nn.Linear(
    resnet_model.fc.in_features,
    NUM_CLASSES
)

resnet_model = resnet_model.to(device)

# ImageNet normalization
IMAGENET_MEAN = torch.tensor(
    [0.485, 0.456, 0.406],
    device=device
).view(1, 3, 1, 1)

IMAGENET_STD = torch.tensor(
    [0.229, 0.224, 0.225],
    device=device
).view(1, 3, 1, 1)

def preprocess_resnet(images):
    images = torch.nn.functional.interpolate(
        images,
        size=(224, 224),
        mode="bilinear",
        align_corners=False
    )

    return (images - IMAGENET_MEAN) / IMAGENET_STD

# Verify configuration
total_params = sum(p.numel() for p in resnet_model.parameters())
trainable_params = sum(
    p.numel() for p in resnet_model.parameters()
    if p.requires_grad
)

print("ResNet-18 ready.")
print("Input size: 224 x 224")
print("Output classes:", resnet_model.fc.out_features)
print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")


# Cell 56 — Test ResNet-18 Preprocessing and Forward Pass

# Take one batch from the training dataset
sample_images = train_data.X[:8].float().div(255.0)
sample_labels = train_data.y[:8]

# Apply preprocessing
processed_images = preprocess_resnet(sample_images)

# Forward pass
resnet_model.eval()

with torch.no_grad():
    sample_logits = resnet_model(processed_images)

print("Original image shape:", sample_images.shape)
print("Processed image shape:", processed_images.shape)
print("Output shape:", sample_logits.shape)

print("\nOutput finite:", torch.isfinite(sample_logits).all().item())
print("Normalized input mean:", processed_images.mean().item())
print("Normalized input std:", processed_images.std().item())


# Cell 57 — ResNet-18 Evaluation

@torch.no_grad()
def evaluate_resnet(model, dataset, batch_size=64):

    model.eval()

    all_predictions = []
    all_labels = []
    total_loss = 0.0
    total_samples = 0

    for start in range(0, len(dataset), batch_size):

        end = min(start + batch_size, len(dataset))

        images = dataset.X[start:end].float().div(255.0)
        labels = dataset.y[start:end]

        images = preprocess_resnet(images)

        logits = model(images)
        loss = F.cross_entropy(logits, labels)

        total_loss += loss.item() * len(labels)
        total_samples += len(labels)

        predictions = logits.argmax(dim=1)

        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return {
        "loss": total_loss / total_samples,
        "accuracy": accuracy_score(all_labels, all_predictions),
        "macro_f1": f1_score(
            all_labels,
            all_predictions,
            average="macro"
        )
    }


# Test evaluation function
resnet_test_metrics = evaluate_resnet(resnet_model, val_data)

print("ResNet validation evaluation function works.")
print(resnet_test_metrics)


# Cell 58 — ResNet-18 Training Configuration

RESNET_CONFIG = {
    "batch_size": 64,
    "learning_rate": 1e-4,
    "weight_decay": 1e-4,
    "max_steps": 2000,
    "eval_every": 100,
    "patience": 10,
    "min_delta": 1e-4
}

RESNET_DIR = CLASSIFICATION_DIR / "resnet18"
RESNET_CHECKPOINT_DIR = RESNET_DIR / "checkpoints"

RESNET_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

print("ResNet-18 configuration:")
print(RESNET_CONFIG)

print("\nCheckpoint directory:", RESNET_CHECKPOINT_DIR)


# Cell 59 — ResNet-18 Training Engine

import copy
import time

def train_resnet(
    model,
    train_dataset,
    val_dataset,
    config,
    seed=42
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"]
    )

    best_val_loss = float("inf")
    best_state = None
    best_step = 0
    patience_counter = 0
    steps = 0

    start_time = time.perf_counter()

    while steps < config["max_steps"]:

        model.train()

        shuffled_indices = torch.randperm(
            len(train_dataset),
            device=device
        )

        for start in range(
            0,
            len(train_dataset),
            config["batch_size"]
        ):

            indices = shuffled_indices[
                start:start + config["batch_size"]
            ]

            images = train_dataset.X[indices].float().div(255.0)
            labels = train_dataset.y[indices]

            # Same geometric augmentation as other image classifiers
            images = augment_images(images)

            # ResNet-specific preprocessing
            images = preprocess_resnet(images)

            optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = F.cross_entropy(logits, labels)

            loss.backward()
            optimizer.step()

            steps += 1

            if (
                steps % config["eval_every"] == 0
                or steps == config["max_steps"]
            ):

                val_metrics = evaluate_resnet(
                    model,
                    val_dataset
                )

                if val_metrics["loss"] < (
                    best_val_loss - config["min_delta"]
                ):

                    best_val_loss = val_metrics["loss"]
                    best_step = steps
                    best_state = copy.deepcopy(model.state_dict())
                    patience_counter = 0

                else:
                    patience_counter += 1

                print(
                    f"Step {steps}/{config['max_steps']} | "
                    f"Val Loss: {val_metrics['loss']:.4f} | "
                    f"Val Accuracy: {val_metrics['accuracy']:.4f} | "
                    f"Val Macro-F1: {val_metrics['macro_f1']:.4f}"
                )

                if patience_counter >= config["patience"]:
                    print("Early stopping triggered.")
                    break

            if steps >= config["max_steps"]:
                break

        if patience_counter >= config["patience"]:
            break

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    training_time = time.perf_counter() - start_time

    if best_state is None:
        raise RuntimeError("No valid best checkpoint was recorded.")

    model.load_state_dict(best_state)

    peak_allocated = (
        torch.cuda.max_memory_allocated() / (1024 ** 2)
        if torch.cuda.is_available() else 0
    )

    peak_reserved = (
        torch.cuda.max_memory_reserved() / (1024 ** 2)
        if torch.cuda.is_available() else 0
    )

    return {
        "model": model,
        "best_step": best_step,
        "steps_completed": steps,
        "best_val_loss": best_val_loss,
        "training_time_s": training_time,
        "peak_gpu_allocated_mb": peak_allocated,
        "peak_gpu_reserved_mb": peak_reserved
    }


print("ResNet-18 training engine defined successfully.")


# Cell 60 — ResNet-18 Training

import json
import subprocess

seed = 42
trial_number = 1

# Reproducible initialization of the new classification head
torch.manual_seed(seed)
np.random.seed(seed)

resnet_model = resnet18(weights=ResNet18_Weights.DEFAULT)
resnet_model.fc = nn.Linear(512, NUM_CLASSES)
resnet_model = resnet_model.to(device)

try:
    git_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_DIR,
        text=True
    ).strip()
except Exception:
    git_commit = "unknown"

resnet_record = {
    "trial": trial_number,
    "seed": seed,
    "config_json": json.dumps(RESNET_CONFIG),
    "gpu": gpu_name,
    "git_commit": git_commit,
    "status": "running"
}

print("Starting ResNet-18 training...")
print("Training images:", len(train_data))
print("Maximum steps:", RESNET_CONFIG["max_steps"])
print("GPU:", gpu_name)

try:
    resnet_result = train_resnet(
        model=resnet_model,
        train_dataset=train_data,
        val_dataset=val_data,
        config=RESNET_CONFIG,
        seed=seed
    )

    resnet_model = resnet_result["model"]
    resnet_metrics = evaluate_resnet(resnet_model, val_data)

    checkpoint_path = RESNET_CHECKPOINT_DIR / "best_resnet18.pt"

    torch.save({
        "model_state_dict": resnet_model.state_dict(),
        "config": RESNET_CONFIG,
        "seed": seed,
        "trial": trial_number,
        "git_commit": git_commit
    }, checkpoint_path)

    resnet_record.update({
        "total_parameters": sum(
            p.numel() for p in resnet_model.parameters()
        ),
        "best_step": resnet_result["best_step"],
        "steps_completed": resnet_result["steps_completed"],
        "val_loss": resnet_metrics["loss"],
        "val_accuracy": resnet_metrics["accuracy"],
        "val_macro_f1": resnet_metrics["macro_f1"],
        "training_time_s": resnet_result["training_time_s"],
        "peak_gpu_allocated_mb": resnet_result["peak_gpu_allocated_mb"],
        "peak_gpu_reserved_mb": resnet_result["peak_gpu_reserved_mb"],
        "checkpoint_path": str(checkpoint_path),
        "status": "completed"
    })

except Exception as error:
    resnet_record.update({
        "status": "failed",
        "error": str(error)
    })
    raise

finally:
    pd.DataFrame([resnet_record]).to_csv(
        RESNET_DIR / "trials.csv",
        index=False
    )

print("\nResNet-18 experiment record saved.")
display(pd.DataFrame([resnet_record]))


# Cell 61 — Verify Selected Model Checkpoints

from pathlib import Path

checkpoint_paths = {
    "Fine-tuned Encoder": (
        CLASSIFICATION_DIR / "finetuned_encoder" /
        "checkpoints" / "trial_1.pt"
    ),
    "Supervised Baseline": (
        CLASSIFICATION_DIR / "supervised_baseline" /
        "checkpoints" / "trial_1.pt"
    ),
    "ResNet-18": RESNET_CHECKPOINT_DIR / "best_resnet18.pt"
}

for model_name, path in checkpoint_paths.items():
    print(f"{model_name}:")
    print(f"  Path: {path}")
    print(f"  Exists: {path.exists()}")
    if path.exists():
        print(f"  Size: {path.stat().st_size / (1024**2):.2f} MB")
    print()


# Cell 62 — Inspect Saved Checkpoints

for model_name, path in checkpoint_paths.items():
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )

    print(f"\n{model_name}")
    print("Checkpoint type:", type(checkpoint))

    if isinstance(checkpoint, dict):
        print("Available keys:", list(checkpoint.keys()))

        for key, value in checkpoint.items():
            if isinstance(value, dict):
                print(f"  {key}: dictionary with {len(value)} entries")
            elif isinstance(value, torch.Tensor):
                print(f"  {key}: tensor {tuple(value.shape)}")
            else:
                print(f"  {key}: {type(value).__name__}")


# Cell 63 — Inspect Probe Training Setup

import inspect

print("Training function signature:")
print(inspect.signature(train_feature_classifier))

print("\nSelected configurations:")
print("Linear Probe:", best_linear_config)
print("MLP Probe:", best_mlp_config)

print("\nFeature shapes:")
print("Train:", train_mu.shape)
print("Validation:", val_mu.shape)

print("\nCheckpoint directory:")
print(CLASSIFICATION_DIR)


# Cell 63 — Recover Selected Probe Configurations

linear_trials = pd.read_csv(
    CLASSIFICATION_DIR / "linear_probe_trials.csv"
)

mlp_trials = pd.read_csv(
    CLASSIFICATION_DIR / "mlp_probe_trials.csv"
)

print("LINEAR PROBE — Available columns:")
print(linear_trials.columns.tolist())
display(linear_trials)

print("\nMLP PROBE — Available columns:")
print(mlp_trials.columns.tolist())
display(mlp_trials)


# Cell 64 — Retrain and Save Final Probes

LINEAR_FINAL_CONFIG = {
    **LINEAR_PROBE_CONFIG,
    "learning_rate": 0.01,
    "weight_decay": 0.0001
}

MLP_FINAL_CONFIG = {
    **MLP_PROBE_CONFIG,
    "learning_rate": 0.001,
    "weight_decay": 0.001
}

PROBE_CHECKPOINT_DIR = CLASSIFICATION_DIR / "probe_checkpoints"
PROBE_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

final_probe_results = {}

# =========================
# 1. Linear Probe
# =========================

seed_everything(42)

linear_final = LinearProbe(latent_dim, NUM_CLASSES).to(device)

linear_result = train_feature_classifier(
    linear_final,
    train_mu, train_labels,
    val_mu, val_labels,
    LINEAR_FINAL_CONFIG,
    seed=42
)

linear_final = linear_result["model"]
linear_metrics = evaluate_classifier(linear_final, val_mu, val_labels)

linear_path = PROBE_CHECKPOINT_DIR / "linear_probe.pt"

torch.save({
    "model_state_dict": linear_final.state_dict(),
    "config": LINEAR_FINAL_CONFIG,
    "seed": 42,
    "val_metrics": linear_metrics
}, linear_path)

final_probe_results["Linear Probe"] = {
    "parameters": sum(p.numel() for p in linear_final.parameters()),
    **linear_metrics,
    "training_time_s": linear_result["training_time_s"],
    "peak_gpu_allocated_mb": linear_result["peak_gpu_allocated_mb"],
    "checkpoint": str(linear_path)
}

# =========================
# 2. MLP Probe
# =========================

seed_everything(42)

mlp_final = MLPProbe(
    latent_dim, HIDDEN_DIM, NUM_CLASSES
).to(device)

mlp_result = train_feature_classifier(
    mlp_final,
    train_mu, train_labels,
    val_mu, val_labels,
    MLP_FINAL_CONFIG,
    seed=42
)

mlp_final = mlp_result["model"]
mlp_metrics = evaluate_classifier(mlp_final, val_mu, val_labels)

mlp_path = PROBE_CHECKPOINT_DIR / "mlp_probe.pt"

torch.save({
    "model_state_dict": mlp_final.state_dict(),
    "config": MLP_FINAL_CONFIG,
    "seed": 42,
    "val_metrics": mlp_metrics
}, mlp_path)

final_probe_results["MLP Probe"] = {
    "parameters": sum(p.numel() for p in mlp_final.parameters()),
    **mlp_metrics,
    "training_time_s": mlp_result["training_time_s"],
    "peak_gpu_allocated_mb": mlp_result["peak_gpu_allocated_mb"],
    "checkpoint": str(mlp_path)
}

display(pd.DataFrame(final_probe_results).T)


# Cell 64A — Reproducibility Helper

import random

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

print("Reproducibility helper defined.")


import inspect

print(inspect.getsource(train_feature_classifier))


# Cell 65 — Load Final Models for Test Evaluation

# 1. Encode TEST images using the frozen VAE
test_mu, test_labels = encode_means(
    vae_model,
    test_data,
    bs=500
)

print("Test latent features:", test_mu.shape)

# 2. Load Fine-tuned Encoder
finetuned_final = create_finetuned_model().to(device)

finetuned_ckpt = torch.load(
    checkpoint_paths["Fine-tuned Encoder"],
    map_location=device,
    weights_only=True
)

finetuned_final.load_state_dict(
    finetuned_ckpt["model_state_dict"]
)
finetuned_final.eval()

# 3. Load Supervised Baseline
baseline_final = SupervisedBaseline(
    latent_dim, NUM_CLASSES
).to(device)

baseline_ckpt = torch.load(
    checkpoint_paths["Supervised Baseline"],
    map_location=device,
    weights_only=True
)

baseline_final.load_state_dict(
    baseline_ckpt["model_state_dict"]
)
baseline_final.eval()

# 4. Load ResNet-18
resnet_final = resnet18(weights=None)
resnet_final.fc = nn.Linear(512, NUM_CLASSES)
resnet_final = resnet_final.to(device)

resnet_ckpt = torch.load(
    checkpoint_paths["ResNet-18"],
    map_location=device,
    weights_only=True
)

resnet_final.load_state_dict(
    resnet_ckpt["model_state_dict"]
)
resnet_final.eval()

# 5. Verify all models
print("\nAll final models loaded.")

print("Linear Probe:", sum(p.numel() for p in linear_final.parameters()))
print("MLP Probe:", sum(p.numel() for p in mlp_final.parameters()))
print("Fine-tuned Encoder:", sum(p.numel() for p in finetuned_final.parameters()))
print("Supervised Baseline:", sum(p.numel() for p in baseline_final.parameters()))
print("ResNet-18:", sum(p.numel() for p in resnet_final.parameters()))


# Cell 66 — Evaluate All Five Classifiers on TEST

test_results = {}

# 1. Linear Probe — latent features
test_results["Linear Probe"] = evaluate_classifier(
    linear_final, test_mu, test_labels
)

# 2. MLP Probe — latent features
test_results["MLP Probe"] = evaluate_classifier(
    mlp_final, test_mu, test_labels
)

# 3. Fine-tuned Encoder — images
test_results["Fine-tuned Encoder"] = evaluate_image_classifier(
    finetuned_final, test_data
)

# 4. Supervised Baseline — images
test_results["Supervised Baseline"] = evaluate_image_classifier(
    baseline_final, test_data
)

# 5. ResNet-18 — resized and normalized images
test_results["ResNet-18"] = evaluate_resnet(
    resnet_final, test_data
)

# Display results
test_results_df = pd.DataFrame(test_results).T

test_results_df["accuracy"] *= 100
test_results_df["macro_f1"] *= 100

test_results_df = test_results_df.rename(columns={
    "accuracy": "test_accuracy_%",
    "macro_f1": "test_macro_f1_%"
})

display(test_results_df.round(4))

# Save final TEST metrics
test_results_df.to_csv(
    CLASSIFICATION_DIR / "final_test_results.csv"
)

print("Final TEST results saved.")


# Cell 67 — Inference Time Benchmark

import time

def measure_inference_time(model, sample_input, preprocess=None,
                           batch_size=64, warmup=10, iterations=50):

    model.eval()
    batches = []

    for _ in range(iterations + warmup):
        batches.append(sample_input[:batch_size])

    with torch.no_grad():

        # Warm-up
        for batch in batches[:warmup]:
            x = preprocess(batch) if preprocess else batch
            model(x)

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        start = time.perf_counter()

        for batch in batches[warmup:]:
            x = preprocess(batch) if preprocess else batch
            model(x)

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

    total_images = iterations * min(batch_size, len(sample_input))

    return {
        "total_time_s": elapsed,
        "ms_per_image": elapsed * 1000 / total_images
    }


inference_results = {}

inference_results["Linear Probe"] = measure_inference_time(
    linear_final, val_mu
)

inference_results["MLP Probe"] = measure_inference_time(
    mlp_final, val_mu
)

inference_results["Fine-tuned Encoder"] = measure_inference_time(
    finetuned_final, val_data.X.float().div(255.0)
)

inference_results["Supervised Baseline"] = measure_inference_time(
    baseline_final, val_data.X.float().div(255.0)
)

inference_results["ResNet-18"] = measure_inference_time(
    resnet_final,
    val_data.X.float().div(255.0),
    preprocess=preprocess_resnet
)

inference_df = pd.DataFrame(inference_results).T
display(inference_df.round(5))


# Cell 68 — Inspect saved classifier results

result_files = {
    "Linear Probe": CLASSIFICATION_DIR / "linear_probe_trials.csv",
    "MLP Probe": CLASSIFICATION_DIR / "mlp_probe_trials.csv",
    "Fine-tuned Encoder": CLASSIFICATION_DIR / "finetuned_encoder" / "trials.csv",
    "Supervised Baseline": CLASSIFICATION_DIR / "supervised_baseline" / "trials.csv",
    "ResNet-18": CLASSIFICATION_DIR / "resnet18" / "trials.csv"
}

for model_name, path in result_files.items():
    print(f"\n{'='*60}")
    print(model_name)
    print("File:", path)

    df = pd.read_csv(path)
    print("Columns:", df.columns.tolist())
    display(df.tail(3))





# Cell 69 — Final Classification Results Table (Table 1.3)

table_13_data = [
    {
        "Model": "Linear Probe",
        "Parameters": 2570,
        "Val Accuracy (%)": 46.8462,
        "Val Macro-F1 (%)": 46.1461,
        "Test Accuracy (%)": 45.00,
        "Test Macro-F1 (%)": 44.2735,
        "Training Time (s)": 2.08638,
        "Peak GPU Memory (MB)": 361.37,
        "Inference (ms/image)": 0.00082
    },
    {
        "Model": "MLP Probe",
        "Parameters": 34186,
        "Val Accuracy (%)": 52.6154,
        "Val Macro-F1 (%)": 52.1250,
        "Test Accuracy (%)": 49.40,
        "Test Macro-F1 (%)": 48.7770,
        "Training Time (s)": 2.44312,
        "Peak GPU Memory (MB)": 362.17,
        "Inference (ms/image)": 0.00236
    },
    {
        "Model": "Fine-tuned Encoder",
        "Parameters": 2791338,
        "Val Accuracy (%)": 72.5385,
        "Val Macro-F1 (%)": 72.2419,
        "Test Accuracy (%)": 70.80,
        "Test Macro-F1 (%)": 70.5636,
        "Training Time (s)": 18.70918,
        "Peak GPU Memory (MB)": 319.35,
        "Inference (ms/image)": 0.05624
    },
    {
        "Model": "Supervised Baseline",
        "Parameters": 2791338,
        "Val Accuracy (%)": 72.6923,
        "Val Macro-F1 (%)": 72.4997,
        "Test Accuracy (%)": 72.80,
        "Test Macro-F1 (%)": 72.5577,
        "Training Time (s)": 18.93008,
        "Peak GPU Memory (MB)": 330.01,
        "Inference (ms/image)": 0.03480
    },
    {
        "Model": "ResNet-18",
        "Parameters": 11181642,
        "Val Accuracy (%)": 98.1538,
        "Val Macro-F1 (%)": 98.1451,
        "Test Accuracy (%)": 97.80,
        "Test Macro-F1 (%)": 97.7887,
        "Training Time (s)": 415.78007,
        "Peak GPU Memory (MB)": 1916.42,
        "Inference (ms/image)": 0.97993
    }
]

table_13 = pd.DataFrame(table_13_data)

display(table_13.round(4))

table_13.to_csv(
    CLASSIFICATION_DIR / "table_1_3_final.csv",
    index=False
)

print("Saved:", CLASSIFICATION_DIR / "table_1_3_final.csv")


# Cell 67 — Linear Probe with 10% Training Labels

EXPERIMENT_SEEDS = [42, 123, 2026]

# Use the same fixed, class-stratified subset
linear_10_features = train_mu[train_10pct_idx]
linear_10_labels = train_labels[train_10pct_idx]

LINEAR_10_RESULTS = []

for seed in EXPERIMENT_SEEDS:

    # Set seed before model initialization
    seed_everything(seed)

    model = LinearProbe(latent_dim, NUM_CLASSES).to(device)

    result = train_feature_classifier(
        model=model,
        train_features=linear_10_features,
        train_labels=linear_10_labels,
        val_features=val_mu,
        val_labels=val_labels,
        config=LINEAR_FINAL_CONFIG,
        seed=seed
    )

    metrics = evaluate_classifier(
        result["model"],
        val_mu,
        val_labels
    )

    record = {
        "model": "Linear Probe",
        "label_fraction": 0.10,
        "seed": seed,
        "val_accuracy": metrics["accuracy"],
        "val_macro_f1": metrics["macro_f1"],
        "training_time_s": result["training_time_s"],
        "peak_gpu_allocated_mb": result["peak_gpu_allocated_mb"],
        "peak_gpu_reserved_mb": result["peak_gpu_reserved_mb"],
        "best_step": result["best_step"],
        "steps_completed": result["steps_completed"]
    }

    LINEAR_10_RESULTS.append(record)

    # Save after every run
    pd.DataFrame(LINEAR_10_RESULTS).to_csv(
        CLASSIFICATION_DIR / "linear_probe_10pct.csv",
        index=False
    )

    print(
        f"Seed {seed} | "
        f"Accuracy: {metrics['accuracy']:.4f} | "
        f"Macro-F1: {metrics['macro_f1']:.4f} | "
        f"Time: {result['training_time_s']:.2f}s"
    )

print("\nLinear Probe — 10% Label Results")
display(pd.DataFrame(LINEAR_10_RESULTS))


# Cell 68 — Fine-tuned Encoder with 10% Training Labels

FINETUNED_10_CONFIG = {
    **IMAGE_TRAIN_CONFIG,
    "learning_rate": 0.001,
    "weight_decay": 0.0001
}

FINETUNED_10_RESULTS = []

for seed in EXPERIMENT_SEEDS:

    # Set seed before initializing the classification head
    seed_everything(seed)

    model = create_finetuned_model()

    result = train_image_classifier(
        model=model,
        train_dataset=train_data,
        val_dataset=val_data,
        config=FINETUNED_10_CONFIG,
        seed=seed,
        train_indices=train_10pct_idx
    )

    metrics = evaluate_image_classifier(
        result["model"],
        val_data
    )

    record = {
        "model": "Fine-tuned Encoder",
        "label_fraction": 0.10,
        "seed": seed,
        "val_accuracy": metrics["accuracy"],
        "val_macro_f1": metrics["macro_f1"],
        "training_time_s": result["training_time_s"],
        "peak_gpu_allocated_mb": result["peak_gpu_allocated_mb"],
        "peak_gpu_reserved_mb": result["peak_gpu_reserved_mb"],
        "best_step": result["best_step"],
        "steps_completed": result["steps_completed"]
    }

    FINETUNED_10_RESULTS.append(record)

    # Save results after every run
    pd.DataFrame(FINETUNED_10_RESULTS).to_csv(
        CLASSIFICATION_DIR / "finetuned_encoder_10pct.csv",
        index=False
    )

    print(
        f"Seed {seed} | "
        f"Accuracy: {metrics['accuracy']:.4f} | "
        f"Macro-F1: {metrics['macro_f1']:.4f} | "
        f"Time: {result['training_time_s']:.2f}s"
    )

print("\nFine-tuned Encoder — 10% Label Results")
display(pd.DataFrame(FINETUNED_10_RESULTS))


# Cell 69 — Supervised Baseline with 10% Training Labels

BASELINE_10_CONFIG = {
    **IMAGE_TRAIN_CONFIG,
    "learning_rate": 0.001,
    "weight_decay": 0.0001
}

BASELINE_10_RESULTS = []

for seed in EXPERIMENT_SEEDS:

    seed_everything(seed)

    # Randomly initialized encoder — no VAE pretrained weights
    model = SupervisedBaseline(latent_dim, NUM_CLASSES).to(device)

    result = train_image_classifier(
        model=model,
        train_dataset=train_data,
        val_dataset=val_data,
        config=BASELINE_10_CONFIG,
        seed=seed,
        train_indices=train_10pct_idx
    )

    metrics = evaluate_image_classifier(
        result["model"],
        val_data
    )

    record = {
        "model": "Supervised Baseline",
        "label_fraction": 0.10,
        "seed": seed,
        "val_accuracy": metrics["accuracy"],
        "val_macro_f1": metrics["macro_f1"],
        "training_time_s": result["training_time_s"],
        "peak_gpu_allocated_mb": result["peak_gpu_allocated_mb"],
        "peak_gpu_reserved_mb": result["peak_gpu_reserved_mb"],
        "best_step": result["best_step"],
        "steps_completed": result["steps_completed"]
    }

    BASELINE_10_RESULTS.append(record)

    pd.DataFrame(BASELINE_10_RESULTS).to_csv(
        CLASSIFICATION_DIR / "supervised_baseline_10pct.csv",
        index=False
    )

    print(
        f"Seed {seed} | "
        f"Accuracy: {metrics['accuracy']:.4f} | "
        f"Macro-F1: {metrics['macro_f1']:.4f} | "
        f"Time: {result['training_time_s']:.2f}s"
    )

print("\nSupervised Baseline — 10% Label Results")
display(pd.DataFrame(BASELINE_10_RESULTS))





# Cell 70 — Generate Table 1.4: Label Efficiency Comparison

# 1. Load the three 10% experiment result files
linear_10_df = pd.read_csv(
    CLASSIFICATION_DIR / "linear_probe_10pct.csv"
)

finetuned_10_df = pd.read_csv(
    CLASSIFICATION_DIR / "finetuned_encoder_10pct.csv"
)

baseline_10_df = pd.read_csv(
    CLASSIFICATION_DIR / "supervised_baseline_10pct.csv"
)

# 2. Combine all individual runs
all_10pct_results = pd.concat(
    [linear_10_df, finetuned_10_df, baseline_10_df],
    ignore_index=True
)

all_10pct_results.to_csv(
    CLASSIFICATION_DIR / "table_1_4_detailed_runs.csv",
    index=False
)

# 3. Full-label validation results from Table 1.3
full_label_results = {
    "Linear Probe": {
        "accuracy": 46.8462,
        "macro_f1": 46.1461
    },
    "Fine-tuned Encoder": {
        "accuracy": 72.5385,
        "macro_f1": 72.2419
    },
    "Supervised Baseline": {
        "accuracy": 72.6923,
        "macro_f1": 72.4997
    }
}

# 4. Calculate mean and standard deviation for each model
summary_records = []

for model_name in full_label_results:

    model_runs = all_10pct_results[
        all_10pct_results["model"] == model_name
    ]

    # Convert accuracy and macro-F1 to percentages
    accuracy_mean = model_runs["val_accuracy"].mean() * 100
    accuracy_std = model_runs["val_accuracy"].std(ddof=1) * 100

    f1_mean = model_runs["val_macro_f1"].mean() * 100
    f1_std = model_runs["val_macro_f1"].std(ddof=1) * 100

    # Full-label metrics
    full_accuracy = full_label_results[model_name]["accuracy"]
    full_f1 = full_label_results[model_name]["macro_f1"]

    summary_records.append({
        "Model": model_name,

        "Val Accuracy (100%)": full_accuracy,
        "Val Macro-F1 (100%)": full_f1,

        "Val Accuracy (10%) Mean": accuracy_mean,
        "Val Accuracy (10%) Std": accuracy_std,

        "Val Macro-F1 (10%) Mean": f1_mean,
        "Val Macro-F1 (10%) Std": f1_std,

        "Accuracy Drop (pp)": full_accuracy - accuracy_mean,
        "Macro-F1 Drop (pp)": full_f1 - f1_mean,

        "Training Time (10%) Mean (s)": model_runs[
            "training_time_s"
        ].mean(),

        "Training Time (10%) Std (s)": model_runs[
            "training_time_s"
        ].std(ddof=1),

        "Peak GPU Memory (10%) Mean (MB)": model_runs[
            "peak_gpu_allocated_mb"
        ].mean()
    })

table_1_4 = pd.DataFrame(summary_records)

# 5. Save the final summary
table_1_4.to_csv(
    CLASSIFICATION_DIR / "table_1_4_summary.csv",
    index=False
)

# 6. Display a report-friendly version
display_table = table_1_4.copy()

display_table["Accuracy (10%) Mean ± Std"] = display_table.apply(
    lambda row: (
        f"{row['Val Accuracy (10%) Mean']:.2f} ± "
        f"{row['Val Accuracy (10%) Std']:.2f}%"
    ),
    axis=1
)

display_table["Macro-F1 (10%) Mean ± Std"] = display_table.apply(
    lambda row: (
        f"{row['Val Macro-F1 (10%) Mean']:.2f} ± "
        f"{row['Val Macro-F1 (10%) Std']:.2f}%"
    ),
    axis=1
)

display_table["Accuracy Drop (pp)"] = display_table[
    "Accuracy Drop (pp)"
].map(lambda x: f"{x:.2f}")

display_table["Macro-F1 Drop (pp)"] = display_table[
    "Macro-F1 Drop (pp)"
].map(lambda x: f"{x:.2f}")

final_columns = [
    "Model",
    "Val Accuracy (100%)",
    "Val Macro-F1 (100%)",
    "Accuracy (10%) Mean ± Std",
    "Macro-F1 (10%) Mean ± Std",
    "Accuracy Drop (pp)",
    "Macro-F1 Drop (pp)"
]

print("TABLE 1.4 — LABEL EFFICIENCY COMPARISON")
display(display_table[final_columns])

print("\nDetailed 10% run statistics:")
display(
    all_10pct_results[
        [
            "model",
            "seed",
            "training_time_s",
            "peak_gpu_allocated_mb",
            "best_step",
            "steps_completed"
        ]
    ]
)

print("\nSaved:")
print(CLASSIFICATION_DIR / "table_1_4_summary.csv")
print(CLASSIFICATION_DIR / "table_1_4_detailed_runs.csv")


# Cell 71 — Confusion Matrix: Best Non-Pretrained Classifier

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import torch
from sklearn.metrics import confusion_matrix

# 1. Select the best classifier based on validation Macro-F1
best_model = baseline_final
best_model.eval()

# 2. Generate predictions on the TEST set
all_predictions = []
all_true_labels = []

with torch.no_grad():
    for start in range(0, len(test_data.X), 128):

        images = test_data.X[start:start + 128].float() / 255.0
        labels = test_data.y[start:start + 128]

        logits = best_model(images)
        predictions = torch.argmax(logits, dim=1)

        all_predictions.extend(predictions.cpu().numpy())
        all_true_labels.extend(labels.cpu().numpy())

all_predictions = np.array(all_predictions)
all_true_labels = np.array(all_true_labels)

# 3. Calculate confusion matrix
cm = confusion_matrix(
    all_true_labels,
    all_predictions,
    labels=np.arange(NUM_CLASSES)
)

# 4. Plot confusion matrix
plt.figure(figsize=(12, 10))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES
)

plt.title("Confusion Matrix — Supervised Baseline (TEST Set)")
plt.xlabel("Predicted Class")
plt.ylabel("True Class")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()

# Save figure
confusion_matrix_path = CLASSIFICATION_DIR / "confusion_matrix_test.png"
plt.savefig(confusion_matrix_path, dpi=300, bbox_inches="tight")
plt.show()

# 5. Find the most confused class pair
cm_without_diagonal = cm.copy()
np.fill_diagonal(cm_without_diagonal, 0)

pair_scores = cm_without_diagonal + cm_without_diagonal.T
np.fill_diagonal(pair_scores, 0)

class_i, class_j = np.unravel_index(
    np.argmax(pair_scores),
    pair_scores.shape
)

print("Best classifier:", "Supervised Baseline")
print("TEST samples:", len(all_true_labels))

print("\nMost confused class pair:")
print(f"{CLASS_NAMES[class_i]} <-> {CLASS_NAMES[class_j]}")

print(
    f"True {CLASS_NAMES[class_i]} predicted as "
    f"{CLASS_NAMES[class_j]}: {cm[class_i, class_j]}"
)

print(
    f"True {CLASS_NAMES[class_j]} predicted as "
    f"{CLASS_NAMES[class_i]}: {cm[class_j, class_i]}"
)

print("\nConfusion matrix saved to:")
print(confusion_matrix_path)

# Save numerical matrix
cm_df = pd.DataFrame(
    cm,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
)

cm_df.to_csv(CLASSIFICATION_DIR / "confusion_matrix_test.csv")

display(cm_df)
