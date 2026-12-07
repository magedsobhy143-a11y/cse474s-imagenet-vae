import time
import copy
import numpy as np
import torch
import torch.nn.functional as F

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from classification_training import augment_images
from classification_evaluation import preprocess_resnet


def extract_ae_features(encoder, dataset, batch_size=256):
    """Extract deterministic-AE features without updating the encoder."""

    encoder.eval()
    features = []
    labels = []

    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            end = min(start + batch_size, len(dataset))

            images = (
                dataset.X[start:end]
                .float()
                .div(255.0)
            )

            z = encoder(images)

            features.append(z)
            labels.append(dataset.y[start:end])

    return torch.cat(features), torch.cat(labels)


def evaluate_feature_classifier(model, features, labels, batch_size=512):
    model.eval()

    all_logits = []
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            end = min(start + batch_size, len(features))

            logits = model(features[start:end])
            y = labels[start:end]

            loss = F.cross_entropy(logits, y)

            total_loss += loss.item() * len(y)
            total_samples += len(y)
            all_logits.append(logits)

    logits = torch.cat(all_logits)
    predictions = logits.argmax(dim=1)

    y_true = labels.cpu().numpy()
    y_pred = predictions.cpu().numpy()

    return {
        "loss": total_loss / total_samples,
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )
    }


def evaluate_image_classifier(model, dataset, batch_size=128):
    model.eval()

    all_logits = []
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

            all_logits.append(logits)
            all_labels.append(labels)

    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)
    predictions = logits.argmax(dim=1)

    y_true = labels.cpu().numpy()
    y_pred = predictions.cpu().numpy()

    return {
        "loss": total_loss / total_samples,
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )
    }


def evaluate_resnet_classifier(model, dataset, batch_size=64):
    model.eval()

    all_logits = []
    all_labels = []
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            end = min(start + batch_size, len(dataset))

            images = dataset.X[start:end].float().div(255.0)
            labels = dataset.y[start:end]

            images = preprocess_resnet(images)
            logits = model(images)

            loss = F.cross_entropy(logits, labels)

            total_loss += loss.item() * len(labels)
            total_samples += len(labels)

            all_logits.append(logits)
            all_labels.append(labels)

    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)
    predictions = logits.argmax(dim=1)

    y_true = labels.cpu().numpy()
    y_pred = predictions.cpu().numpy()

    return {
        "loss": total_loss / total_samples,
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )
    }


def train_feature_classifier(
    model,
    train_features,
    train_labels,
    val_features,
    val_labels,
    config,
    seed=42
):
    """Train a frozen-feature linear or MLP classifier."""

    torch.manual_seed(seed)
    np.random.seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    optimizer = torch.optim.AdamW(
        model.classifier.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"]
    )

    best_val_loss = float("inf")
    best_state = None
    best_step = 0
    patience_counter = 0
    step = 0

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()

    while step < config["max_steps"]:
        model.train()

        indices = torch.randperm(
            len(train_features),
            device=train_features.device
        )

        for start in range(0, len(indices), config["batch_size"]):
            batch_indices = indices[start:start + config["batch_size"]]

            x = train_features[batch_indices]
            y = train_labels[batch_indices]

            optimizer.zero_grad(set_to_none=True)

            logits = model.classifier(x)
            loss = F.cross_entropy(logits, y)

            loss.backward()
            optimizer.step()

            step += 1

            if (
                step % config["eval_every"] == 0
                or step == config["max_steps"]
            ):
                metrics = evaluate_feature_classifier(
                    model.classifier,
                    val_features,
                    val_labels
                )

                if metrics["loss"] < best_val_loss - config["min_delta"]:
                    best_val_loss = metrics["loss"]
                    best_state = copy.deepcopy(
                        model.classifier.state_dict()
                    )
                    best_step = step
                    patience_counter = 0
                else:
                    patience_counter += 1

                if patience_counter >= config["patience"]:
                    break

            if step >= config["max_steps"]:
                break

        if (
            patience_counter >= config["patience"]
            or step >= config["max_steps"]
        ):
            break

    if best_state is None:
        raise RuntimeError("Feature classifier did not produce a checkpoint.")

    model.classifier.load_state_dict(best_state)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start_time

    return {
        "model": model,
        "best_step": best_step,
        "steps_completed": step,
        "best_val_loss": best_val_loss,
        "training_time_s": elapsed
    }


def train_image_model(
    model,
    train_dataset,
    val_dataset,
    config,
    seed=42,
    train_indices=None,
    resnet=False
):
    """Train an image classifier with validation-based early stopping."""

    torch.manual_seed(seed)
    np.random.seed(seed)

    device = train_dataset.X.device

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    if train_indices is None:
        train_indices = torch.arange(
            len(train_dataset),
            device=device
        )
    else:
        train_indices = torch.as_tensor(
            train_indices,
            dtype=torch.long,
            device=device
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"]
    )

    best_val_loss = float("inf")
    best_state = None
    best_step = 0
    patience_counter = 0
    steps = 0

    start_time = time.perf_counter()

    while steps < config["max_steps"]:
        model.train()

        shuffled = train_indices[
            torch.randperm(len(train_indices), device=device)
        ]

        for start in range(0, len(shuffled), config["batch_size"]):
            indices = shuffled[start:start + config["batch_size"]]

            images = train_dataset.X[indices].float().div(255.0)
            labels = train_dataset.y[indices]

            images = augment_images(images)

            if resnet:
                images = preprocess_resnet(images)

            optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = F.cross_entropy(logits, labels)

            loss.backward()
            optimizer.step()

            steps += 1

            if (
                steps % config["eval_every"] == 0
                or steps == config["max_steps"]
            ):
                if resnet:
                    metrics = evaluate_resnet_classifier(
                        model,
                        val_dataset
                    )
                else:
                    metrics = evaluate_image_classifier(
                        model,
                        val_dataset
                    )

                print(
                    f"Step {steps}/{config['max_steps']} | "
                    f"Val loss: {metrics['loss']:.4f} | "
                    f"Accuracy: {metrics['accuracy']:.4f} | "
                    f"Macro-F1: {metrics['macro_f1']:.4f}"
                )

                if metrics["loss"] < best_val_loss - config["min_delta"]:
                    best_val_loss = metrics["loss"]
                    best_state = copy.deepcopy(model.state_dict())
                    best_step = steps
                    patience_counter = 0
                else:
                    patience_counter += 1

                if patience_counter >= config["patience"]:
                    break

            if steps >= config["max_steps"]:
                break

        if (
            patience_counter >= config["patience"]
            or steps >= config["max_steps"]
        ):
            break

    if best_state is None:
        raise RuntimeError("Image classifier did not produce a checkpoint.")

    model.load_state_dict(best_state)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start_time

    peak_memory = (
        torch.cuda.max_memory_allocated() / (1024 ** 2)
        if torch.cuda.is_available()
        else 0.0
    )

    return {
        "model": model,
        "best_step": best_step,
        "steps_completed": steps,
        "best_val_loss": best_val_loss,
        "training_time_s": elapsed,
        "peak_gpu_memory_mb": peak_memory
    }


def collect_predictions(model, dataset, resnet=False, batch_size=128):
    """Collect predictions, logits, probabilities and labels."""

    model.eval()

    logits_list = []
    labels_list = []

    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            end = min(start + batch_size, len(dataset))

            images = dataset.X[start:end].float().div(255.0)
            labels = dataset.y[start:end]

            if resnet:
                images = preprocess_resnet(images)

            logits = model(images)

            logits_list.append(logits.cpu())
            labels_list.append(labels.cpu())

    logits = torch.cat(logits_list)
    labels = torch.cat(labels_list)

    probabilities = torch.softmax(logits, dim=1)
    predictions = probabilities.argmax(dim=1)

    return {
        "labels": labels.numpy(),
        "predictions": predictions.numpy(),
        "logits": logits.numpy(),
        "probabilities": probabilities.numpy(),
        "confusion_matrix": confusion_matrix(
            labels.numpy(),
            predictions.numpy(),
            labels=list(range(10))
        ),
        "classification_report": classification_report(
            labels.numpy(),
            predictions.numpy(),
            labels=list(range(10)),
            output_dict=True,
            zero_division=0
        )
    }
