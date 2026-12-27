# Autoencoder Experiments: Predictions vs. Results

## Experimental setup

All four experiments used the same dataset and training configuration:

- Training images: 11,700
- Validation images: 1,300
- Epochs: 60
- Batch size: 128
- Learning rate: 0.0001
- Optimizer: Adam
- Reconstruction loss: Mean Squared Error (MSE)
- Random seed: 42
- Device: NVIDIA Tesla T4 GPU

The experiments changed one main factor at a time.

## Initial predictions

1. A larger latent dimension was expected to provide better reconstruction quality.
2. Reducing the latent dimension was expected to increase reconstruction error.
3. Denoising training was expected to help the model reconstruct clean images from noisy inputs.
4. Denoising was expected to require slightly more computation.

## Actual results

| Run | Latent dimension | Denoising | Best validation MSE | Training time |
|---|---:|---|---:|---:|
| Run 1 | 256 | No | 0.007286 | 173.60 s |
| Run 2 | 64 | No | 0.013785 | 170.60 s |
| Run 3 | 16 | No | 0.023603 | 169.61 s |
| Run 4 | 256 | Yes | 0.007568 | 179.56 s |

## Predictions vs. observations

### 1. Effect of latent dimension

The prediction was confirmed.

- Latent dimension 256 achieved the lowest validation MSE.
- Latent dimension 64 produced a higher reconstruction error.
- Latent dimension 16 produced the highest reconstruction error.

This shows that, for this model and dataset, a larger latent representation preserved more information and improved reconstruction quality.

### 2. Effect of denoising

The denoising model successfully trained using noisy input images and clean reconstruction targets.

Its best validation MSE was 0.007568.

The denoising validation procedure used noisy validation inputs and clean targets. The standard experiments used clean validation inputs and clean targets. Therefore, the validation MSE values are not a direct like-for-like comparison.

### 3. Computational cost

All experiments completed in approximately 170–180 seconds.

Peak GPU memory usage:

- Run 1: 385.47 MB
- Run 2: 367.87 MB
- Run 3: 363.35 MB
- Run 4: 391.47 MB

The denoising experiment used the most GPU memory and had the longest training time.

## Final conclusion

The experiments demonstrate that latent dimension has a clear effect on reconstruction quality. The 256-dimensional standard Autoencoder achieved the best clean-input validation reconstruction error.

The denoising Autoencoder also learned to reconstruct clean images from noisy inputs, demonstrating its ability to handle corrupted image data.

All four experiments completed 60 epochs successfully. Their metrics, training curves, and best checkpoints were saved.

## Reproducibility

All experiments used random seed 42 and the same training configuration except for the intended experimental variable.

The test dataset was not used to select or tune the Autoencoder configurations.

# Milestone 2: Efficient classifier (small MobileNetV2)
Author: Nouran Abdelmonem Shahin. Written on 2026-12-26, before any training run.

Rules: batch size 64, at most 2000 steps, early stopping on VAL loss, horizontal flip only, at most 4 trials.

Prediction:
- The best trial will reach a VAL macro-F1 between 68% and 75%, close to the Milestone 1 supervised baseline (72.50%).
- It will use fewer than half the parameters of that baseline (2,791,338).
- A learning rate of 1e-3 will do better than 1e-4.

Why: depthwise separable convolutions need far fewer weights, and skip connections help training. However, 2000 steps is only about 11 epochs, and flipping is weak augmentation, so I do not expect a large gain in accuracy.

# Milestone 2: VAE-GAN and NAdam Study
Author: Nouran Abdelmonem Shahin. Written on 2026-12-26, before any Member 5 training runs.

## Predictions

### VAE-GAN
1. The discriminator may learn faster than the generator during early training, potentially causing unstable adversarial updates.
2. Adversarial training is expected to improve visual realism and image details compared with the original VAE.
3. The VAE-GAN is not necessarily expected to achieve lower pixel-wise reconstruction error than the original VAE, because adversarial and reconstruction objectives optimize different properties.
4. Training stability is expected to depend strongly on balancing the generator and discriminator updates and their loss contributions.

### NAdam learning-rate study
The three learning rates will match Member 3's Adam study for a fair optimizer comparison: 3e-4, 1e-3, and 3e-3.

1. The intermediate learning rate (1e-3) is expected to provide the best balance between convergence speed and stability.
2. The smallest learning rate (3e-4) is expected to converge more slowly.
3. The largest learning rate (3e-3) is expected to be more prone to unstable updates or validation instability.

These are hypotheses and will be evaluated using validation results and recorded training behavior. Failed and unstable runs will also be documented.

