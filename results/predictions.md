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

---

# Milestone 2 - Step 3: Image generation (predictions)

Author: Maged Sobhy (member 4). Written on 2026-12-26, before running any generation.

1. N(0, I) vs. a Gaussian fitted to the TRAIN latent means: I expect about the same FID.
   Why: the VAE was trained with a KL term (beta = 1) that pulls the latent codes towards N(0, I).
2. Classifier agreement of class-conditional samples: I expect 30-50%.
   Why: VAE samples are blurry and the classes overlap in latent space, but colour and
   background should still identify some classes (chance is 10%).
3. Per class: highest agreement for agaric and snow leopard, lowest for garter snake and kit fox.
   Why: the latent space mainly encodes colour and background. (Class ranking suggested by
   an AI tool and accepted by me.)
4. VAE vs. VAE-GAN: I expect the VAE-GAN to have a lower FID and a higher reconstruction MSE.
   Why: the adversarial loss favours sharper, more realistic images over pixel-wise accuracy.

---

# Milestone 2 - Step 2: Optimiser study, RMSprop (predictions)

Author: Maged Sobhy (member 4). Written on 2026-12-26, before running any RMSprop run.

Setup: Milestone 1 supervised baseline with the shared config configs/supervised_baseline.yaml
(batch 64, at most 5000 steps, random crop, flip and colour jitter). Only the optimiser changes.
Learning rates 1e-4, 3e-4 and 1e-3; other RMSprop settings are the PyTorch defaults.

1. I expect 3e-4 to give the highest VAL macro-F1.
   Why: it is a middle ground: 1e-4 is stable but slow, 1e-3 is faster but may oscillate.
2. I expect the best RMSprop VAL macro-F1 to be 75-80%.
   Why: more training steps and stronger augmentation than in Milestone 1 (72.5%).

---

# Milestone 2 predictions: residual classifier and SGD (member 1: Hamed Emad)

Written on Sun 27/12/2026, before any training run of member 1. Teammates' MobileNetV2 and RMSprop results were already in the repository.

## Small ResNet vs. M1 Supervised Baseline
Prediction: the small ResNet (about 2.8 M parameters, from scratch) will **not** beat the
Supervised Baseline on VAL macro-F1. 
Reason: it is much deeper, so it may overfit the 11,700 training images.

## SGD with Nesterov momentum (0.9), learning rates 0.01 / 0.03 / 0.1
Prediction: **0.01** will give the best VAL macro-F1.
Reason: smaller steps give a quieter and more stable training.
The range is log-spaced (about a factor of 3 between values).

---

# Milestone 2 predictions: Adam learning-rate study (member 3: Tarek)

Written on Sun 27/12/2026, before any Adam run. Teammates' AdamW, RMSprop and SGD results were already in the repository.

Setup: supervised baseline with configs/supervised_baseline.yaml. Only the optimiser changes: Adam with learning rates 1e-4, 3e-4 and 1e-3 (log-spaced).

1. I expect 3e-4 to give the highest VAL macro-F1.
   Why: 1e-4 may be too slow and 1e-3 may give noisier updates.
2. I expect the best Adam VAL macro-F1 to be 78-83%.
   Why: Adam adds momentum to RMSprop-style scaling, and RMSprop reached about 78-80%.

---

# Milestone 2 predictions: Vision Transformer (member 3: Tarek)

Written on Sun 27/12/2026, before any ViT run. Teammates' ResNet and MobileNetV2 results were already in the repository.

Setup: ViT from scratch (8x8 patches, width 192, depth 6, 3 heads, about 2.7 M parameters), configs/vit_small.yaml. At most 4 trials. Trial 1: lr 3e-4. Trial 2: lr 1e-3. Trial 3: lr 1e-4. Trial 4: patch size 4 with the best of these learning rates.

1. I expect the ViT **not** to beat the small ResNet on VAL macro-F1. I expect 70-80%.
   Why: a ViT has no convolutional bias for locality, and 11,700 training images are few for training it from scratch.
2. I expect lr 3e-4 to be the best of the three learning rates.
   Why: transformers often become unstable at 1e-3, and 1e-4 may be too slow for 5000 steps.
3. I expect patch size 4 to do slightly better than patch size 8 but train more slowly.
   Why: it keeps finer detail but gives four times more tokens.

---

# Milestone 2 predictions: Adam learning-rate study on the small ResNet (member 3: Tarek)

Written on Sun 27/12/2026, before any Adam run. The team moved the optimiser study from the supervised baseline to the small ResNet, so this replaces my earlier Adam prediction, which was never run. Member 1's AdamW ResNet results were already in the repository.

Setup: configs/resnet_small.yaml. Only the optimiser changes: Adam with learning rates 3e-4, 1e-3 and 3e-3 (log-spaced around the best AdamW value).

1. I expect 1e-3 to give the highest VAL macro-F1.
   Why: it was the best of the three AdamW learning rates on this model.
2. I expect the best Adam VAL macro-F1 to be 89-92%.
   Why: with weight decay as small as 1e-5, Adam should behave much like AdamW, which reached 91.15%.

---

# Milestone 2 predictions: step 5, generated images with 10% labels (member 3: Tarek)

Written on Sun 27/12/2026, before the six step 5 runs. I had seen a 200-step smoke test (seed 42) in which ratio 1 was lower than ratio 0.

Setup: small ResNet with the best optimiser setting, 1,170 real images, ratio 0 vs. ratio 1 (1,170 VAE images, class-conditional Gaussians fitted on the 10% only), 3 seeds each, same number of steps.

1. I expect ratio 1 **not** to improve mean VAL macro-F1 by more than the standard deviation; it may be slightly worse.
   Why: the generator is fitted on the same 1,170 labelled images, so it adds little new information, and VAE images are blurry.

---

# Milestone 2 predictions: RMSprop on the small ResNet (member 4: Maged Sobhy)

Written on 27/12/2026, before any RMSprop run on the ResNet. Teammates' AdamW and
Adam ResNet results were already known.

Setup: configs/resnet_small.yaml, learning rates 1e-4, 3e-4 and 1e-3. Only the
optimiser changes.

1. Best learning rate: 3e-4
2. Best VAL macro-F1 range: 85-95%

Why: 3e-4 is the middle value: 1e-4 may learn too slowly within the step budget and
1e-3 may be noisier. The ResNet already reached about 88-91% with AdamW and Adam.