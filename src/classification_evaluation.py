"""Evaluation utilities for classification experiments."""

import torch
import torch.nn.functional as F

from sklearn.metrics import accuracy_score, f1_score


def evaluate_classifier(model, features, labels, batch_size=512):
    model.eval()

    all_logits = []
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            end = start + batch_size

            x = features[start:end]
            y = labels[start:end]

            logits = model(x)
            loss = F.cross_entropy(logits, y)

            total_loss += loss.item() * len(y)
            total_samples += len(y)

            all_logits.append(logits)

    logits = torch.cat(all_logits)
    predictions = logits.argmax(dim=1)

    accuracy = accuracy_score(
        labels.cpu().numpy(),
        predictions.cpu().numpy()
    )

    macro_f1 = f1_score(
        labels.cpu().numpy(),
        predictions.cpu().numpy(),
        average="macro"
    )

    return {
        "loss": total_loss / total_samples,
        "accuracy": accuracy,
        "macro_f1": macro_f1
    }


def evaluate_image_classifier(model, dataset, batch_size=128):
    model.eval()

    all_predictions = []
    all_labels = []
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            end = min(start + batch_size, len(dataset))

            images = dataset.X[start:end].float().div(255.0)
            labels = dataset.y[start:end]

            logits = model(images)
            loss = F.cross_entropy(logits, labels)

            total_loss += loss.item() * len(labels)
            total_samples += len(labels)

            all_predictions.extend(logits.argmax(dim=1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return {
        "loss": total_loss / total_samples,
        "accuracy": accuracy_score(all_labels, all_predictions),
        "macro_f1": f1_score(
            all_labels,
            all_predictions,
            average="macro"
        )
    }


def preprocess_resnet(images):
    """Resize images and apply ImageNet normalization."""
    images = F.interpolate(
        images,
        size=(224, 224),
        mode="bilinear",
        align_corners=False
    )

    mean = images.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = images.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    return (images - mean) / std


@torch.no_grad()
def evaluate_resnet(model, dataset, batch_size=64):
    model.eval()

    all_predictions = []
    all_labels = []
    total_loss = 0.0
    total_samples = 0

    for start in range(0, len(dataset), batch_size):
        end = min(start + batch_size, len(dataset))

        images = dataset.X[start:end].float().div(255.0)
        labels = dataset.y[start:end]

        images = preprocess_resnet(images)
        logits = model(images)

        loss = F.cross_entropy(logits, labels)

        total_loss += loss.item() * len(labels)
        total_samples += len(labels)

        predictions = logits.argmax(dim=1)

        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return {
        "loss": total_loss / total_samples,
        "accuracy": accuracy_score(all_labels, all_predictions),
        "macro_f1": f1_score(
            all_labels,
            all_predictions,
            average="macro"
        )
    }



def measure_inference_time(
    model,
    sample_input,
    preprocess=None,
    batch_size=64,
    warmup=10,
    iterations=50
):
    """Measure model inference time and average latency per image."""

    import time

    model.eval()

    batches = [
        sample_input[:batch_size]
        for _ in range(iterations + warmup)
    ]

    with torch.no_grad():

        # Warm-up iterations
        for batch in batches[:warmup]:
            x = preprocess(batch) if preprocess else batch
            model(x)

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        start = time.perf_counter()

        # Actual timing iterations
        for batch in batches[warmup:]:
            x = preprocess(batch) if preprocess else batch
            model(x)

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

    total_images = iterations * min(batch_size, len(sample_input))

    return {
        "total_time_s": elapsed,
        "ms_per_image": elapsed * 1000 / total_images
    }
