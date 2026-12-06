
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
