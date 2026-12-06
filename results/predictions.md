<!-- ملف التوقعات كامل، السطر ده مش بيظهر في الصفحة فسيبه زي ما هو -->
# Predictions

## VAE settings study
Written by: Tarek

Default: latent size 128, beta 1, KL warm-up on.

- A smaller latent size (e.g. 32) will have fewer active units but a
  similar reconstruction error.
- A larger beta will give blurrier reconstructions, fewer active units
  and a lower KL term.
- KL warm-up off with beta 1 risks posterior collapse early in training,
  with many inactive units.

## Update after the VAE study (Dec 6, 2026, added by Maged)
Actual result on VAL: lat256_b1_wu1 had the lowest negative ELBO (258.4), then lat128_b1_wu0 (259.9) and lat128_b1_wu1 (261.0). KL warm-up off was slightly better than on at latent 128 (259.9 vs 261.0), but the gap is about 1 nat with one seed, so it is within noise. Beta 4 lost units (80 of 128 active).

Prediction check (one right, two wrong):
- Smaller latent (32): wrong. All 32 units were active, but the reconstruction error was not similar: MSE 0.01944 against 0.01322 at latent 128, and the negative ELBO was 301.2 against 261.0.
- Larger beta (4): right. Reconstruction error rose (MSE 0.01994 against 0.01322), active units fell (80 of 128 against 127) and the KL fell (23.4 against 71.6).
- KL warm-up off: wrong. All 128 units were active at the end and the negative ELBO was slightly better than with warm-up (259.9 against 261.0).
