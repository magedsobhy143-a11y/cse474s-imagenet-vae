# Member 4 notes (Maged Sobhy), Milestone 2

Branch: m2-member4-generation. Last update: 2026-12-27 00:15.

## Done
- Setup: GitHub Desktop, branch, merge of main, Colab secret GH_TOKEN, notebooks/member4_colab.ipynb.
- Predictions committed before the runs (results/predictions.md).
- Generation code: src/generate.py, configs/generation.yaml, tests/test_generate.py.
- VAE vae_lat256_b1_wu1_s0: prior, fitted-Gaussian and per-class grids (100% and 10% class fits),
  VAL reconstructions. VAL reconstruction MSE per pixel = 0.01317.
- RMSprop on the supervised baseline (configs/supervised_baseline.yaml, seed 42):

| lr   | VAL acc | VAL macro-F1 | best step | steps to 90% of best acc | time (s) |
|------|---------|--------------|-----------|--------------------------|----------|
| 1e-4 | 79.62   | 79.50        | 3300      | 1000                     | 44       |
| 3e-4 | 79.54   | 79.44        | 3100      | 1300                     | 42       |
| 1e-3 | 78.38   | 78.43        | 2900      | 2400                     | 41       |

  1e-4 and 3e-4 are practically tied (one seed). Prediction: best lr 3e-4 (not confirmed, 1e-4 is
  0.06 points higher), macro-F1 75-80% (confirmed).

## Remaining
- FID (5,000 images; also 10,000 + KID as in the project description), classifier agreement,
  copy check.
- Table 2.3 for VAE and VAE-GAN.
- Report section and AI-tool disclosure.

## Waiting for
- Member 5: VAE-GAN checkpoint.
- Member 2 / team: best classifier of the optimiser study (for the final agreement).
- Team decision: MobileNet trials used 2000 steps and flip only; shared configs use 5000 steps
  and crop, flip, jitter.
