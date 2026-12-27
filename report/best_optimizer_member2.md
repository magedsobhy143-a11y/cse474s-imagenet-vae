# Best Optimizer Setting — Member 2

## Selected Configuration

- Model: `resnet_small`
- Width: 32
- Blocks per stage: 2
- Dropout: 0
- Parameters: 2,797,610
- Config: `configs/resnet_small.yaml`
- Reference main commit: `ff1dffe`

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
- Checkpoint selection / early stopping metric: Validation macro-F1
- Patience: 10
- Minimum delta: 1e-4
- Augmentation: Random crop (padding 4), horizontal flip, colour jitter 0.1
- Random seeds: 42, 123, 2026

## Results Across Three Seeds

| Seed | Best Step | Total Steps | VAL Accuracy | VAL Macro-F1 | Training Time (s) | Peak GPU Memory (MB) |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 4700 | 5000 | 91.2308% | 91.2301% | 481.73 | 948.02 |
| 123 | 3700 | 4700 | 91.1538% | 91.1274% | 448.33 | 948.02 |
| 2026 | 3500 | 4500 | 91.0769% | 91.1059% | 428.91 | 948.02 |

## Mean and Standard Deviation

Sample standard deviation (`ddof=1`) across the three seeds:

| Metric | Mean | Standard Deviation |
|---|---:|---:|
| VAL Accuracy | 91.1538% | 0.0769% |
| VAL Macro-F1 | 91.1545% | 0.0664% |
| Training Time | 452.99 s | 26.72 s |
| Peak GPU Memory | 948.02 MB | 0.00 MB |

The three runs achieved very similar validation performance, with low variation across random seeds.

## Training Curves

The following figures show the validation metrics and loss curves across all three seeds:

- `results/figures/member2_sgd_validation_curves.png`
- `results/figures/member2_sgd_loss_curves.png`

## Result Files

- `results/member2_sgd_seed_results.csv`
- `results/member2_sgd_seed_summary.csv`

## Hardware

- GPU: NVIDIA Tesla T4

## Evaluation Notes

- Optimizer selection is based on validation results only.
- The test set was not used for optimizer selection.
- Each seed has its own training run and checkpoint.
- The actual number of steps differs between runs because of early stopping.
- The reported aggregate metrics are calculated from the three completed seed runs.
- Test evaluation remains separate from optimizer selection.

## Checkpoints

Best checkpoints are saved under:

`results/optimizer_seed_checkpoints/`

Google Drive backup status: Not yet verified.
