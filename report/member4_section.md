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
and the best classifier of the optimiser
study, the small ResNet trained with SGD with Nesterov momentum (lr 0.03, seed 42, VAL accuracy 91.23 %). Reconstruction MSE is
per pixel and channel on VAL, images in [0, 1], decoding the latent mean. The copy check finds, for a
generated image, the TRAIN image with the smallest pixel RMSE.

## Results

### Table 2.3: Generation

| Model | Samples | FID 5k | KID 5k | FID 10k | KID 10k | Agreement | VAL MSE | Training time (s) |
|---|---|---|---|---|---|---|---|---|
| VAE | N(0, I) | 215.51 | 0.1806 | 213.45 | 0.1804 | - | 0.01317 | 159.5 |
| VAE | fitted Gaussian | 227.00 | 0.1914 | 224.91 | 0.1909 | - | 0.01317 | 159.5 |
| VAE | class-conditional | 229.03 | 0.1882 | 227.80 | 0.1896 | 16.12 % | 0.01317 | 159.5 |
| VAE-GAN | N(0, I) | 262.12 | 0.2432 | 260.22 | 0.2433 | - | 0.01283 | 406.0 |
| VAE-GAN | fitted Gaussian | 272.83 | 0.2540 | 270.62 | 0.2532 | - | 0.01283 | 406.0 |
| VAE-GAN | class-conditional | 269.73 | 0.2439 | 268.17 | 0.2448 | 19.24 % | 0.01283 | 406.0 |

The VAE-GAN training time is the adversarial stage only; it starts from the trained VAE.

### Agreement per class (%)

| Class | VAE | VAE-GAN |
|---|---|---|
| garter snake | 0.0 | 0.2 |
| Boston bull | 92.2 | 4.8 |
| miniature schnauzer | 0.0 | 24.4 |
| kit fox | 17.8 | 91.2 |
| snow leopard | 0.0 | 0.0 |
| horse cart | 0.0 | 10.0 |
| recreational vehicle | 0.0 | 1.0 |
| sleeping bag | 51.2 | 41.6 |
| turnstile | 0.0 | 0.8 |
| agaric | 0.0 | 18.4 |

Figures: `results/figures/gen_{vae,vaegan}_{prior,gaussian,per_class}.png`,
`recon_{vae,vaegan}.png` (same VAL images), `copy_check_{vae,vaegan}.png`.

### Interpretation (starting from the predictions)

1. *N(0, I) vs. fitted Gaussian: predicted about the same FID.* Not confirmed: N(0, I) was better by
   about 11 FID points for both models. A possible reason, which we did not test, is that the latent means
   have a standard deviation of about 0.4 per dimension, so N(0, I) gives more widely spread codes.
2. *Agreement: predicted 30-50 %.* Not confirmed: the VAE reached 16.1 % and the VAE-GAN 19.2 %. Chance is 10 %.
3. *Predicted highest for agaric and snow leopard, lowest for garter snake and kit fox.* Mostly wrong.
   Snow leopard and garter snake were near zero for both models. The predictions collapse onto a few
   classes: Boston bull (92 %) and sleeping bag (51 %) for the VAE, kit fox (91 %) and sleeping bag (42 %)
   for the VAE-GAN. A high value for one class therefore mostly reflects the classifier's preference on
   blurry generated images, not good samples of that class.
4. *VAE-GAN: predicted lower FID and higher MSE.* Both wrong: FID and KID got worse, while the MSE went
   down slightly (0.01317 to 0.01283). The VAE-GAN grids show a regular checkerboard-like pattern, a
   likely cause of the worse FID and a failure case of this adversarial setup. Agreement rose by only
   3 points, from a single seed, so we do not read it as better samples.

An earlier agreement measurement with a weaker classifier (the Milestone 1 supervised baseline, VAL
accuracy 79.62 %) gave 26.4 % and 34.5 %; its run records are kept in `results/runs/`. The stronger
classifier agrees less, so the measured agreement depends strongly on which classifier judges the samples.

FID fell by about 2 points from 5,000 to 10,000 images, as expected from its small-sample bias.

**Copy check.** The median distance to the nearest TRAIN image was 0.142 (VAE) and 0.145 (VAE-GAN),
against 0.196 for real VAL images; the minima were 0.075 and 0.084 (VAL). The closest generated images
are nearly uniform blurry patches, and we saw no copied image in the pairs shown. Pixel distance favours
blurry images, so it is a weak test.

**Choice of generator for Step 5.** The VAE has the lower FID, so it should be used.

### RMSprop (Table 2.2 rows)

Small ResNet (`configs/resnet_small.yaml`, the best of the Milestone 2 classifiers trained so far), seed 42,
weight decay 1e-5; only the optimiser changes (other RMSprop settings are PyTorch defaults). The three
learning rates are log-spaced and centred low, because 1e-4 and 3e-4 had beaten 1e-3 in earlier RMSprop
runs on the Milestone 1 supervised baseline (kept in `results/runs/`).

| lr | VAL accuracy (%) | VAL macro-F1 (%) | Steps to 90 % of the run's best accuracy | Training time (s) |
|---|---|---|---|---|
| 1e-4 | 89.23 | 89.30 | 1000 | 534 |
| 3e-4 | 90.00 | 89.93 | 1300 | 584 |
| 1e-3 | 74.54 | 73.85 | 700 | 207 |

We predicted that 3e-4 would be best with a macro-F1 of 85-95 %; both were confirmed. 1e-4 was 0.6 points
behind, which with one seed may not be a real difference. RMSprop was very sensitive to a high learning
rate: at 1e-3 the macro-F1 fell by about 16 points and early stopping ended the run at step 1700 (best at
step 700). Its 700 steps to 90 % refer to its own much lower best accuracy, so they do not mean it was faster.

## Limitations

One seed per run; Inception features were designed for larger natural images than 64 x 64; agreement
depends on the classifier used to judge the samples.

## AI-tool disclosure

I used Claude (Anthropic) to plan the tasks, write the generation and evaluation code, the Colab
notebooks and the table script, explain the methods, suggest the per-class ranking in prediction 3, and
draft this section. I ran the experiments on Google Colab; all numbers come from the run records.
