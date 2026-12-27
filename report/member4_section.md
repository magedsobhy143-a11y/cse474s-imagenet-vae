# Member 4: Generation with the decoder, and RMSprop (Maged Sobhy)

## Methods

**Models.** The VAE is `vae_lat256_b1_wu1_s0` from Milestone 1 (latent size 256, beta = 1, KL warm-up).
The VAE-GAN is Member 5's final checkpoint (`member5_vaegan_final`, initialised from that VAE,
10 epochs, adversarial weight 10).

**Sampling.** Every TRAIN image is encoded once, without augmentation, and only the latent mean is kept.
Codes are drawn (a) from N(0, I), (b) from one full-covariance Gaussian fitted to all TRAIN means, and
(c) for class-conditional images, from one Gaussian per class with Ledoit-Wolf shrinkage. We chose one
shrinkage Gaussian rather than a mixture because a 256-dimensional full covariance has about 33,000
free values while a class has 1,170 images (117 in the 10 % setting).

**Metrics.** FID and KID use torchmetrics 1.9.0 with the Inception-v3 network of torch-fidelity, against
all 11,700 TRAIN images, with 5,000 and 10,000 generated images. FID is biased for small samples: the
2048-dimensional mean and covariance are estimated with noise, which adds to the distance, so values are
only compared at the same sample size. Classifier agreement uses 500 class-conditional samples per class
and the supervised baseline trained with RMSprop (lr 1e-4, VAL accuracy 79.62 %). Reconstruction MSE is
per pixel and channel on VAL, images in [0, 1], decoding the latent mean. The copy check finds, for a
generated image, the TRAIN image with the smallest pixel RMSE.

## Results

### Table 2.3: Generation

| Model | Samples | FID 5k | KID 5k | FID 10k | KID 10k | Agreement | VAL MSE | Training time (s) |
|---|---|---|---|---|---|---|---|---|
| VAE | N(0, I) | 215.51 | 0.1805 | 213.45 | 0.1806 | - | 0.01317 | 159.5 |
| VAE | fitted Gaussian | 227.00 | 0.1913 | 224.91 | 0.1908 | - | 0.01317 | 159.5 |
| VAE | class-conditional | 229.03 | 0.1883 | 227.80 | 0.1896 | 26.42 % | 0.01317 | 159.5 |
| VAE-GAN | N(0, I) | 262.12 | 0.2432 | 260.22 | 0.2434 | - | 0.01283 | 406.0 |
| VAE-GAN | fitted Gaussian | 272.83 | 0.2544 | 270.62 | 0.2533 | - | 0.01283 | 406.0 |
| VAE-GAN | class-conditional | 269.73 | 0.2442 | 268.17 | 0.2449 | 34.48 % | 0.01283 | 406.0 |

The VAE-GAN training time is the adversarial stage only; it starts from the trained VAE.

### Agreement per class (%)

| Class | VAE | VAE-GAN |
|---|---|---|
| garter snake | 0.6 | 3.2 |
| Boston bull | 9.6 | 10.6 |
| miniature schnauzer | 24.8 | 38.2 |
| kit fox | 44.0 | 58.6 |
| snow leopard | 0.2 | 4.8 |
| horse cart | 20.4 | 26.6 |
| recreational vehicle | 38.8 | 51.6 |
| sleeping bag | 88.6 | 72.8 |
| turnstile | 10.2 | 19.8 |
| agaric | 27.0 | 58.6 |

Figures: `results/figures/gen_{vae,vaegan}_{prior,gaussian,per_class}.png`,
`recon_{vae,vaegan}.png` (same VAL images), `copy_check_{vae,vaegan}.png`.

### Interpretation (starting from the predictions)

1. *N(0, I) vs. fitted Gaussian: predicted about the same FID.* Not confirmed: N(0, I) was better by
   about 11 FID points for both models. A possible reason, which we did not test, is that the latent means
   have a standard deviation of about 0.4 per dimension, so N(0, I) gives more widely spread codes.
2. *Agreement: predicted 30-50 %.* The VAE reached 26.4 % (below the range) and the VAE-GAN 34.5 %
   (inside it). Chance is 10 %.
3. *Predicted highest for agaric and snow leopard, lowest for garter snake and kit fox.* Mostly wrong.
   Sleeping bag was highest; snow leopard and garter snake were lowest; kit fox was among the highest.
   Agreement is very uneven, so a high value for one class may partly reflect the classifier's preference
   for that class on blurry images (not tested).
4. *VAE-GAN: predicted lower FID and higher MSE.* Both wrong: FID and KID got worse, while the MSE went
   down slightly (0.01317 to 0.01283). The VAE-GAN grids show a regular checkerboard-like pattern, a
   likely cause of the worse FID and a failure case of this adversarial setup. Agreement still improved,
   which shows that FID and agreement measure different things.

FID fell by about 2 points from 5,000 to 10,000 images, as expected from its small-sample bias.

**Copy check.** The median distance to the nearest TRAIN image was 0.142 (VAE) and 0.145 (VAE-GAN),
against 0.196 for real VAL images; the minima were 0.075 and 0.084 (VAL). The closest generated images
are nearly uniform blurry patches, and we saw no copied image in the pairs shown. Pixel distance favours
blurry images, so it is a weak test.

**Choice of generator for Step 5.** The VAE has the lower FID, so it should be used.

### RMSprop (Table 2.2 rows)

Supervised baseline, shared config, seed 42; only the optimiser changes (PyTorch defaults,
weight decay 1e-5 as in the config).

| lr | VAL accuracy (%) | VAL macro-F1 (%) | Steps to 90 % of best accuracy | Training time (s) |
|---|---|---|---|---|
| 1e-4 | 79.62 | 79.50 | 1000 | 44.1 |
| 3e-4 | 79.54 | 79.44 | 1300 | 42.5 |
| 1e-3 | 78.38 | 78.43 | 2400 | 40.9 |

We predicted that 3e-4 would be best and that macro-F1 would reach 75-80 %. The range was right.
1e-4 was 0.06 points above 3e-4, which with one seed is a tie. 1e-3 was about 1 point lower and much
slower to reach 90 % of its best accuracy.

## Limitations

One seed per run; Inception features were designed for larger natural images than 64 x 64; the
agreement classifier may change once the best optimiser setting is chosen.

## AI-tool disclosure

I used Claude (Anthropic) to plan the tasks, write the generation and evaluation code, the Colab
notebooks and the table script, explain the methods, suggest the per-class ranking in prediction 3, and
draft this section. I ran the experiments on Google Colab; all numbers come from the run records.
