# Member 4 notes (Maged Sobhy), Milestone 2

Branch: m2-member4-generation. Last update: 2026-12-27 02:20.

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

- FID, KID, agreement and copy check for VAE and VAE-GAN (src/evaluate_generation.py).
- Table 2.3 (src/make_table_2_3.py, results/table_2_3.csv). VAE FID is lower, so Step 5 should use the VAE.
- Report section draft: report/member4_section.md.

## Remaining
- Pull Request and merge (Create a merge commit).
- Rerun agreement if the team's best classifier differs.
- Read the report section and prepare for the oral.

## Waiting for
- Member 2 / team: best optimiser setting (seeds 43 and 44 are needed if it is RMSprop lr 1e-4).
- Member 5: remove the .pt file from their branch before merging; fix the src/generate.py name clash.
- Team decision: MobileNet trials used 2000 steps and flip only; shared configs use 5000 steps
  and crop, flip, jitter.
