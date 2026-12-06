"""Training utilities for classification experiments."""

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F

from classification_evaluation import evaluate_classifier


def augment_images(images):
    """Apply random horizontal flipping to a batch of images."""
    images = images.clone()

    flip_mask = torch.rand(
        images.size(0),
        device=images.device
    ) < 0.5

    images[flip_mask] = torch.flip(
        images[flip_mask],
        dims=[3]
    )

    return images


def train_feature_classifier(
    model,
    train_features,
    train_labels,
    val_features,
    val_labels,
    config,
    seed=42
):
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"]
    )

    batch_size = config["batch_size"]
    max_steps = config["max_steps"]

    best_val_loss = float("inf")
    best_state = None
    best_step = 0
    patience_counter = 0
    step = 0

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    start_time = time.perf_counter()
    model.train()

    while step < max_steps:
        indices = torch.randperm(
            len(train_features),
            device=train_features.device
        )

        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start:start + batch_size]

            x = train_features[batch_indices]
            y = train_labels[batch_indices]

            optimizer.zero_grad(set_to_none=True)

            logits = model(x)
            loss = F.cross_entropy(logits, y)

            loss.backward()
            optimizer.step()

            step += 1

            if step % config["eval_every"] == 0 or step == max_steps:
                val_metrics = evaluate_classifier(
                    model, val_features, val_labels
                )

                if val_metrics["loss"] < best_val_loss - config["min_delta"]:
                    best_val_loss = val_metrics["loss"]
                    best_state = copy.deepcopy(model.state_dict())
                    best_step = step
                    patience_counter = 0
                else:
                    patience_counter += 1

                if patience_counter >= config["patience"]:
                    break

            if step >= max_steps:
                break

        if patience_counter >= config["patience"] or step >= max_steps:
            break

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    training_time = time.perf_counter() - start_time

    if best_state is not None:
        model.load_state_dict(best_state)

    peak_allocated = (
        torch.cuda.max_memory_allocated() / (1024 ** 2)
        if torch.cuda.is_available() else 0
    )

    peak_reserved = (
        torch.cuda.max_memory_reserved() / (1024 ** 2)
        if torch.cuda.is_available() else 0
    )

    return {
        "model": model,
        "best_step": best_step,
        "steps_completed": step,
        "best_val_loss": best_val_loss,
        "training_time_s": training_time,
        "peak_gpu_allocated_mb": peak_allocated,
        "peak_gpu_reserved_mb": peak_reserved
    }


def train_image_classifier(
    model,
    train_dataset,
    val_dataset,
    config,
    seed=42,
    train_indices=None
):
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
    steps_completed = 0

    start_time = time.perf_counter()

    while steps_completed < config["max_steps"]:
        model.train()

        shuffled_indices = train_indices[
            torch.randperm(len(train_indices), device=device)
        ]

        for start in range(0, len(shuffled_indices), config["batch_size"]):
            batch_indices = shuffled_indices[
                start:start + config["batch_size"]
            ]

            images = train_dataset.X[batch_indices].float().div(255.0)
            labels = train_dataset.y[batch_indices]

            images = augment_images(images)

            optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = F.cross_entropy(logits, labels)

            loss.backward()
            optimizer.step()

            steps_completed += 1

            if (
                steps_completed % config["eval_every"] == 0
                or steps_completed == config["max_steps"]
            ):
                from classification_evaluation import evaluate_image_classifier

                val_metrics = evaluate_image_classifier(model, val_dataset)

                if val_metrics["loss"] < best_val_loss - config["min_delta"]:
                    best_val_loss = val_metrics["loss"]
                    best_state = copy.deepcopy(model.state_dict())
                    best_step = steps_completed
                    patience_counter = 0
                else:
                    patience_counter += 1

                if patience_counter >= config["patience"]:
                    break

            if steps_completed >= config["max_steps"]:
                break

        if (
            patience_counter >= config["patience"]
            or steps_completed >= config["max_steps"]
        ):
            break

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    training_time = time.perf_counter() - start_time

    if best_state is not None:
        model.load_state_dict(best_state)

    peak_allocated = (
        torch.cuda.max_memory_allocated() / (1024 ** 2)
        if torch.cuda.is_available() else 0
    )

    peak_reserved = (
        torch.cuda.max_memory_reserved() / (1024 ** 2)
        if torch.cuda.is_available() else 0
    )

    return {
        "model": model,
        "best_step": best_step,
        "steps_completed": steps_completed,
        "best_val_loss": best_val_loss,
        "training_time_s": training_time,
        "peak_gpu_allocated_mb": peak_allocated,
        "peak_gpu_reserved_mb": peak_reserved
    }



def train_resnet(model, train_dataset, val_dataset, config, seed=42):
    """Train ResNet-18 with early stopping on validation loss."""
    from classification_evaluation import (
        evaluate_resnet,
        preprocess_resnet
    )

    torch.manual_seed(seed)
    np.random.seed(seed)

    device = train_dataset.X.device

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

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

        shuffled_indices = torch.randperm(
            len(train_dataset),
            device=device
        )

        for start in range(0, len(train_dataset), config["batch_size"]):
            indices = shuffled_indices[
                start:start + config["batch_size"]
            ]

            images = train_dataset.X[indices].float().div(255.0)
            labels = train_dataset.y[indices]

            images = augment_images(images)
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
                val_metrics = evaluate_resnet(model, val_dataset)

                if val_metrics["loss"] < best_val_loss - config["min_delta"]:
                    best_val_loss = val_metrics["loss"]
                    best_step = steps
                    best_state = copy.deepcopy(model.state_dict())
                    patience_counter = 0
                else:
                    patience_counter += 1

                print(
                    f"Step {steps}/{config['max_steps']} | "
                    f"Val Loss: {val_metrics['loss']:.4f} | "
                    f"Val Accuracy: {val_metrics['accuracy']:.4f} | "
                    f"Val Macro-F1: {val_metrics['macro_f1']:.4f}"
                )

                if patience_counter >= config["patience"]:
                    print("Early stopping triggered.")
                    break

            if steps >= config["max_steps"]:
                break

        if patience_counter >= config["patience"]:
            break

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    training_time = time.perf_counter() - start_time

    if best_state is None:
        raise RuntimeError("No valid best checkpoint was recorded.")

    model.load_state_dict(best_state)

    peak_allocated = (
        torch.cuda.max_memory_allocated() / (1024 ** 2)
        if torch.cuda.is_available() else 0
    )

    peak_reserved = (
        torch.cuda.max_memory_reserved() / (1024 ** 2)
        if torch.cuda.is_available() else 0
    )

    return {
        "model": model,
        "best_step": best_step,
        "steps_completed": steps,
        "best_val_loss": best_val_loss,
        "training_time_s": training_time,
        "peak_gpu_allocated_mb": peak_allocated,
        "peak_gpu_reserved_mb": peak_reserved
    }
