"""Functions for latent space analysis: t-SNE, traversals, interpolation, overlap."""
import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist


def plot_tsne(mus, ys, class_names, seed=42, save_path=None):
    """2D t-SNE of latent means, coloured by class."""
    from sklearn.manifold import TSNE
    mus_np = mus.cpu().numpy()
    ys_np = ys.cpu().numpy()
    tsne = TSNE(n_components=2, perplexity=30, random_state=seed, init='pca')
    mus_2d = tsne.fit_transform(mus_np)

    plt.figure(figsize=(9, 7))
    for class_id in range(len(class_names)):
        mask = ys_np == class_id
        plt.scatter(mus_2d[mask, 0], mus_2d[mask, 1],
                    label=f"{class_id}: {class_names[class_id]}", s=15, alpha=0.7)
    plt.title("t-SNE of VAE latent means (VAL set)")
    plt.xlabel("t-SNE dim 1")
    plt.ylabel("t-SNE dim 2")
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    return mus_2d


def traverse_dimension(model, mus, dim_to_vary, image_idx=0, steps=None, save_path=None):
    """Decode a row of images varying one latent dimension, others fixed."""
    if steps is None:
        steps = torch.linspace(-3, 3, 7)
    base_vector = mus[image_idx].clone()
    decoded_images = []
    with torch.no_grad():
        for step in steps:
            z = base_vector.clone()
            z[dim_to_vary] = step
            img = model.decoder(z.unsqueeze(0))
            decoded_images.append(img.squeeze(0).cpu())

    fig, axes = plt.subplots(1, len(steps), figsize=(14, 2))
    for ax, img, step in zip(axes, decoded_images, steps):
        ax.imshow(img.permute(1, 2, 0).clamp(0, 1).numpy())
        ax.set_title(f"{step:.1f}")
        ax.axis('off')
    plt.suptitle(f"Traversal of latent dim {dim_to_vary} (image {image_idx})")
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    return decoded_images


def interpolate(model, mus, idx_a, idx_b, n_steps=7, save_path=None, title=None):
    """Decode images along the straight line between two latent means."""
    A, B = mus[idx_a], mus[idx_b]
    t_values = torch.linspace(0, 1, n_steps)
    decoded = []
    with torch.no_grad():
        for t in t_values:
            z = (1 - t) * A + t * B
            img = model.decoder(z.unsqueeze(0))
            decoded.append(img.squeeze(0).cpu())

    fig, axes = plt.subplots(1, len(t_values), figsize=(14, 2))
    for ax, img, t in zip(axes, decoded, t_values):
        ax.imshow(img.permute(1, 2, 0).clamp(0, 1).numpy())
        ax.set_title(f"t={t:.2f}")
        ax.axis('off')
    plt.suptitle(title or "Latent interpolation")
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    return decoded


def class_overlap_table(mus, ys, class_names):
    """Centroid distances and nearest-neighbour confusion counts per class pair."""
    mus_np = mus.cpu().numpy()
    ys_np = ys.cpu().numpy()
    n_classes = len(class_names)

    centroids = np.stack([mus_np[ys_np == c].mean(axis=0) for c in range(n_classes)])
    centroid_dist = cdist(centroids, centroids)

    all_dist = cdist(mus_np, mus_np)
    np.fill_diagonal(all_dist, np.inf)
    nearest_class = ys_np[all_dist.argmin(axis=1)]

    confusion_count = np.zeros((n_classes, n_classes), dtype=int)
    for true_c, nn_c in zip(ys_np, nearest_class):
        confusion_count[true_c, nn_c] += 1

    import pandas as pd
    rows = []
    for i in range(n_classes):
        for j in range(n_classes):
            if i < j:
                rows.append({
                    "class_a": class_names[i],
                    "class_b": class_names[j],
                    "centroid_distance": centroid_dist[i, j],
                    "confusions_a_to_b": confusion_count[i, j],
                    "confusions_b_to_a": confusion_count[j, i],
                    "total_confusion": confusion_count[i, j] + confusion_count[j, i],
                })
    return pd.DataFrame(rows).sort_values("total_confusion", ascending=False)
