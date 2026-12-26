
CSE474s Fall 2026. This repository part builds the dataset used by every other part of the project.

## Classes
| Label | WordNet ID | Class |
|---|---|---|
| 0 | n01735189 | garter snake |
| 1 | n02096585 | Boston bull |
| 2 | n02097047 | miniature schnauzer |
| 3 | n02119789 | kit fox |
| 4 | n02128757 | snow leopard |
| 5 | n03538406 | horse cart |
| 6 | n04065272 | recreational vehicle |
| 7 | n04235860 | sleeping bag |
| 8 | n04501370 | turnstile |
| 9 | n12998815 | agaric |

## Preprocessing
Each image is converted to RGB, center-cropped to a square (side = min(width, height)), and resized to 64x64 with bilinear interpolation. The same function is used for TRAIN, VAL and TEST.

## Splits
- TRAIN+VAL: the 1,300 training images of each class (13,000 total). VAL is a stratified 10% (130 per class), seed 42. TRAIN has 11,700 images.
- TEST: the 50 official ILSVRC-2012 validation images of each class (500 total), labels from LOC_val_solution.csv.

## Split index files
All files are in `results/splits/`. Every index is a position inside the
arrays of `t13_subset.npz`, so everyone uses identical splits.
- `train_idx.npy`: 11,700 positions of TRAIN inside the 13,000 TRAIN+VAL images (`names`).
- `val_idx.npy`: 1,300 positions of VAL inside the same 13,000 images.
- `train_10pct_idx.npy`: 1,170 positions inside `X_train` (117 per class),
  drawn once with seed 42. It is the labelled 10% subset used in both
  milestones and must never be redrawn.
- TEST has no index file: its 500 images are stored directly as `X_test`,
  `y_test` and `test_names`.

## Dataset file integrity
`t13_subset.npz` is kept on Google Drive (never in this repository).
SHA-256: `85e38fcce6bae6968eb78dfd9e35017d059e9322c9666252cfb48db9fbb530db`
Check it before using the file; every member must use this exact file.

## Rebuild the subset from the raw ImageNet files
Accept the ImageNet terms of access, then attach the ImageNet Object Localization Challenge data to a Kaggle notebook (do not download it) and run:

    python src/build_subset.py --root /kaggle/input/competitions/imagenet-object-localization-challenge --out t13_subset.npz

The output file contains X_train, y_train, X_val, y_val, X_test, y_test, train_idx, val_idx, names and test_names. Images are never committed to this repository.

## Load the dataset
    d = np.load("t13_subset.npz")
    X_train, y_train = d["X_train"], d["y_train"]

## Reproduce Table 1.1
    python src/make_table_1_1.py --root

## Member 5 – VAE-GAN Training & Evaluation Handoff

### 1. Objective

Member 5 was responsible for implementing and training a VAE-GAN model initialized from the selected pretrained VAE checkpoint.

The objective was to combine VAE reconstruction and latent regularization with adversarial training, producing a trained VAE-GAN checkpoint for downstream evaluation and comparison.

### 2. Model and Training Setup

- **Initialization:** Selected pretrained VAE checkpoint.
- **Encoder and Decoder:** Initialized from the pretrained VAE and fine-tuned during adversarial training.
- **Discriminator:** Initialized and trained from scratch.
- **Training epochs:** 10
- **Batch size:** 64
- **Random seed:** 42
- **Generator learning rate:** 0.0001
- **Discriminator learning rate:** 0.00002
- **Adversarial loss weight:** 10.0
- **Reconstruction loss weight:** 1.0
- **KL divergence weight:** 1.0
- **Hardware:** NVIDIA Tesla T4 GPU

### 3. Training and Monitoring

The training pipeline records:

- Generator and Discriminator losses.
- Real and fake Discriminator losses.
- Generator adversarial loss.
- Reconstruction loss.
- KL divergence.
- Real and fake Discriminator accuracy.
- Validation reconstruction MSE.
- Per-epoch FID.

FID monitoring uses:
- 11,700 real images from the training split.
- 2,048 generated prior samples per epoch.

The pipeline also monitors possible Discriminator dominance to help identify training instability.

### 4. Final Training Results

| Metric | Result |
|---|---:|
| Completed epochs | 10 |
| Final FID | 267.3720 |
| Best FID | 260.9376 |
| Best FID epoch | 2 |
| Final validation reconstruction MSE | 0.012829 |
| Peak GPU memory | 3,871.7 MB |
| Training time | 257.7 seconds |
| Possible Discriminator dominance | Not detected |

**Observation:** FID improved during the early epochs, reached its best value at Epoch 2, increased during the middle epochs, and decreased again toward the final epoch. Best and final FID values are therefore reported separately.

### 5. Final Artifacts

| Artifact | Repository path | Purpose |
|---|---|---|
| Trained checkpoint | `checkpoints/member5_vaegan_final_c5d8b2b.pt` | Model weights for downstream evaluation |
| Training curves | `results/curves/member5_vaegan_final_c5d8b2b.csv` | Per-epoch training losses, validation metrics, and FID |
| Run metadata | `results/runs/member5_vaegan_final.json` | Configuration, execution metadata, metrics, and checkpoint SHA-256 |

### 6. Previous Diagnostic Experiments

Additional diagnostic and experimental outputs from earlier VAE-GAN runs are preserved under the `results/` directory.

These include pilot runs, stability experiments, and FID smoke-test results. They are retained separately from the final training run for traceability.

### 7. Handoff to Member 4

The trained checkpoint is provided to Member 4 for downstream evaluation.

The remaining evaluation tasks include:

- Final FID and KID evaluation.
- Classifier agreement evaluation.
- Comparison against the VAE baseline.
- Reporting the corresponding results in Table 2.3.

**Important:** The per-epoch FID values reported above are training-monitoring results using 2,048 generated samples. They should not be confused with the final evaluation results produced by Member 4.

### 8. Completion Status

Member 5's VAE-GAN implementation, training run, checkpoint generation, training curves, and run metadata have been completed and pushed to the `m2-member5-vaegan-nadam` branch.

Latest output commit: `4fdd0a8`

