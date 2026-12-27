# Member 1 notes (Hamed Emad)

Last update: Sun 27/12/2026, 19:12. All scores are VAL, seed 42.

## Done
- Shared config-driven training code, checkpoint resume, run records, evaluation script.
- Small ResNet, AdamW, 3 trials: lr 0.001 = 91.15% macro-F1 (best), lr 0.0003 = 88.32%, lr 0.003 = 90.38%.
- Supervised Baseline (AdamW): 79.18% macro-F1. Fine-tuned encoder (AdamW): 80.59%.
- SGD + Nesterov on the Supervised Baseline: lr 0.01 = 75.24%, lr 0.03 = 82.11%, lr 0.1 diverged.
  Superseded: the optimizer study moved to the small ResNet. Member 2 ran SGD there
  (best: lr 0.03, 91.23%).
- ResNet curve and block diagram script: scripts/plot_resnet.py.

## Predictions vs. results
- Predicted the small ResNet would not beat the Supervised Baseline. Wrong: 91.15% vs. 79.18%.
- Predicted SGD lr 0.01 would be best (on the baseline). Wrong: 0.03 was better.

## Remaining
- Table 2.1, TEST evaluation (once per final model), member 1 report section, AI-tool disclosure.

## Waiting on
- Member 3: ViT run records and checkpoint (not on GitHub).
- Team: which ResNet is final (AdamW lr 0.001 or SGD lr 0.03).
- Member 2: upload the SGD ResNet checkpoint to Drive; fix best_optimizer_member2.md
  (train.py stops early on VAL macro-F1, not VAL loss).
