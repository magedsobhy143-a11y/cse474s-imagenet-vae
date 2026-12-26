# Member 5 Session Notes — VAE-GAN

## Implemented pipeline
- Initialize the 256-dimensional VAE from the selected Milestone 1 checkpoint.
- Initialize the convolutional discriminator from scratch with spectral normalization.
- Alternate one discriminator update and one generator (encoder + decoder) update per training batch.
- Generator objective: `lambda_adv * BCE(fake, real) + lambda_recon * reconstruction_SSE + beta * KL`.
- Discriminator objective: average of real and fake BCE losses; real labels use 0.9 smoothing.
- Inception features are used only for FID evaluation, never as a training objective.
- FID real statistics are fitted on TRAIN only; prior FID is calculated each epoch using at least 2,048 generated images.
- Checkpoints preserve VAE, discriminator, both optimizer states, epoch, step, and history for resume.

## Training configuration
The initial final-training budget is 10 epochs (a practical time budget, not a mandated project constant), batch size 64, seed 42, generator LR 1e-4, discriminator LR 2e-5, adversarial weight 10, reconstruction weight 1, and KL beta 1.

## Results
Populate this section only after an actual GPU run. Do not insert estimated metrics.

## Handoff
The checkpoint's `model` key contains the VAE encoder/decoder state expected by `src/generate.py`; discriminator and optimizer states are stored in `extra`.
