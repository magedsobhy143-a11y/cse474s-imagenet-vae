# Predictions

## VAE settings study
Written by: YOUR NAME, DATE

Default: latent size 128, beta 1, KL warm-up on.

- A smaller latent size (e.g. 32) will have fewer active units but a
  similar reconstruction error.
- A larger beta will give blurrier reconstructions, fewer active units
  and a lower KL term.
- KL warm-up off with beta 1 risks posterior collapse early in training,
  with many inactive units.
