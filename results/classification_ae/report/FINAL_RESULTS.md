# Deterministic Autoencoder Classification — Final Results

## Dataset and evaluation

- Test images: 500
- Number of classes: 10
- Evaluation checkpoints: 20
- Test set was not used for model training or hyperparameter selection.

## Best individual classifier

ImageNet-pretrained ResNet-18, seed 123.

- Test accuracy: 97.8%
- Test macro-F1: 97.8012%
- Correct predictions: 489 / 500

## ResNet-18 performance across seeds

- Mean test accuracy: 0.97%
- Test accuracy standard deviation: 0.00 percentage points
- Mean test macro-F1: 0.97%
- Macro-F1 standard deviation: 0.00 percentage points

## Main findings

1. ImageNet-pretrained ResNet-18 achieved the best classification performance.
2. Fine-tuning the autoencoder encoder improved classification compared with frozen linear and MLP probes.
3. At 100% label availability, the randomly initialized supervised baseline slightly outperformed the fine-tuned autoencoder.
4. Reducing training labels to 10% decreased performance for both fine-tuned AE and supervised models.
5. The frozen autoencoder representation was not sufficiently discriminative for this classification task.

## Figures

- `figures/best_classifier_confusion_matrix.png`
- `figures/best_classifier_normalized_confusion_matrix.png`
- `figures/test_accuracy_comparison.png`
- `figures/test_macro_f1_comparison.png`
- `figures/label_efficiency_comparison.png`

## Tables

- `tables/model_comparison.csv`
- `tables/individual_seed_results.csv`
- `tables/best_classifier_per_class_metrics.csv`
- `tables/best_classifier_normalized_confusion_matrix.csv`

## Evaluation artifacts

The original per-checkpoint metrics, confusion matrices, and predictions are preserved in:

`final_test_evaluation/`
