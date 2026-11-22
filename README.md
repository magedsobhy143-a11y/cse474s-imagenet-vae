# CSE474s - VAE on ImageNet (Team Project, Fall 2026)

Private team repository for the CSE474s project: training and studying a Variational
Autoencoder (VAE) and a VAE-GAN on a subset of ImageNet (ILSVRC / imagenet-1k).

**Keep this repository private until marks are published.**

## Repository layout

| Folder | Contents |
|---|---|
| `src/` | All source code (models, training, evaluation, data pipeline). |
| `tests/` | Tests for the code in `src/`. |
| `configs/` | Experiment configurations (`.yaml` / `.toml` / `.cfg` / `.ini`). |
| `results/` | Result tables (CSV) and figures. |
| `results/runs/` | One small JSON file per training run (including failed/abandoned runs; a resumed run updates the same file and adds up training time). Each record: member who ran it, commit hash, configuration and seed, GPU, training time, peak GPU memory, final metrics. Tables are generated from these files. |
| `results/predictions.md` | Before each main study, commit what you expect and why, with the name of the member who wrote it. A wrong prediction is fine. |
| `results/checkpoints.csv` | Lists every model used in the tables with its cloud-storage link and SHA-256 hash. Weights live in cloud storage, never in this repo. |
| `notebooks/` | Jupyter / Colab notebooks. |
| `report/` | Milestone reports as PDF (m1, m2). |

## Dataset: rebuild, never commit

The dataset is **never committed** to this repository. ImageNet requires accepting its
terms of access (noncommercial research and education) and must never be redistributed.

To rebuild the team's subset:

1. Download the raw ImageNet files from your approved source (ILSVRC / imagenet-1k)
   after accepting the terms of access.
2. Place the raw files under `data/` (gitignored).
3. Run the subset/split index script in `src/` (to be added) to regenerate the team's
   class subset and the split index files.

To reproduce one results table: run the table-generation script in `src/` (to be added);
it reads the JSON run records in `results/runs/` and writes the CSV to `results/`.

## Commit conventions (assessed)

- Each member commits **from their own GitHub account** with a **consistent name and
  email** (including the GitHub no-reply address when committing from github.com or
  Colab). Commit messages describe the change.
- Commit **steadily, every week**. Activity is judged from the weekly chart; long
  silences followed by large commits are discussed in the oral assessment.
- **Never force-push.** Merge pull requests only with **"Create a merge commit"**
  (squash and rebase merging are disabled in the repo settings). Do not delete a
  branch before it is merged.
- Keep data, images, and model checkpoints out of the repo (see `.gitignore`); link
  large files from cloud storage.
- Tag the submitted commits `m1-final` and `m2-final`.
