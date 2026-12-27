# Best Optimizer Setting — Member 2

## Selected Configuration

- Model: resnet_small
- Width: 32
- Blocks per stage: 2
- Dropout: 0
- Parameters: 2,797,610
- Config: configs/resnet_small.yaml
- Reference main commit: ff1dffe

## Optimizer

- Optimizer: SGD with Nesterov
- Learning rate: 0.03
- Momentum: 0.9
- Weight decay: 1e-5
- Schedule: Constant

## Training Configuration

- Batch size: 64
- Maximum steps: 5,000
- Evaluation interval: 100 steps
- Early stopping metric: Validation loss
- Patience: 10
- Minimum delta: 1e-4
- Augmentation: Random crop (padding 4), horizontal flip, colour jitter 0.1
- Seed: 42

## Seed 42 Results

- Validation accuracy: 91.23%
- Validation macro-F1: 91.23%
- Best step: 4,700
- Training time: approximately 482 seconds
- Hardware: Tesla T4
- Peak GPU memory: 948 MB

## Additional Seeds

- Seed 123: Pending
- Seed 2026: Pending

## Evaluation Notes

The optimizer selection is based on validation results only.
The test set has not been used for this selection.

The checkpoint has not yet been uploaded to Google Drive.
