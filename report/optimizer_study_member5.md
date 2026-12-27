# Member 5 — Optimizer Study

## Objective
Compare Adam and NAdam on the selected `resnet_small` classifier
using the same training setup and learning-rate candidates.

## Experimental setup
- Model: `resnet_small`
- Dataset: T13 subset
- Random seed: 42
- Weight decay: 1e-5
- Batch size: 64
- Maximum steps: 5,000
- Evaluation interval: 100 steps
- Early-stopping patience: 10
- Minimum improvement: 0.0001
- Learning-rate schedule: constant
- Augmentation: RandomCrop (padding=4), horizontal flip, ColorJitter (0.1)
- Hardware: NVIDIA Tesla T4
- Training subset: full training set

## Results

| Optimizer | Learning Rate | Validation Macro-F1 |
|---|---:|---:|
| Adam | 0.0003 | 89.640% |
| Adam | 0.0010 | 90.400% |
| Adam | 0.0030 | 88.390% |
| NAdam | 0.0003 | 90.905% |
| NAdam | 0.0010 | 88.338% |
| NAdam | 0.0030 | 88.239% |

## Best observed configuration
- Optimizer: NAdam
- Learning rate: 0.0003
- Validation Macro-F1: 90.905%
- Best step: 3,400

The best NAdam run exceeded the best Adam result by approximately
0.505 percentage points under this experimental setup.

## Interpretation
NAdam performed best at learning rate 0.0003, while Adam performed
best at learning rate 0.001. The results show that optimizer performance
depends on the learning rate.

This comparison uses one fixed random seed. Therefore, the observed
difference should not be interpreted as statistically conclusive
evidence of general optimizer superiority.

## Run records
The three NAdam run records are stored in:
- `results/runs/nadam_resnet_lr0.0003_s42.json`
- `results/runs/nadam_resnet_lr0.001_s42.json`
- `results/runs/nadam_resnet_lr0.003_s42.json`

Checkpoint metadata and SHA256 hashes are recorded in
`results/checkpoints.csv`.
