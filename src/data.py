"""Loads t13_subset.npz and serves batches.

Images: uint8 NHWC on disk -> float32 NCHW in [0, 1] per batch.
"""
import numpy as np
import torch


class GPUData:
    def __init__(self, X, y, device="cuda"):
        x = torch.from_numpy(X).permute(0, 3, 1, 2).contiguous()
        self.X = x.to(device)  # uint8, saves memory
        self.y = torch.from_numpy(y).long().to(device)

    def __len__(self):
        return len(self.X)

    def batches(self, bs, shuffle=False):
        n = len(self.X)
        dev = self.X.device
        if shuffle:
            idx = torch.randperm(n, device=dev)
        else:
            idx = torch.arange(n, device=dev)
        for i in range(0, n, bs):
            j = idx[i:i + bs]
            yield self.X[j].float().div_(255.0), self.y[j]


def load_t13(npz_path, device="cuda"):
    d = np.load(npz_path)
    out = {}
    for s in ("train", "val", "test"):
        out[s] = GPUData(d[f"X_{s}"], d[f"y_{s}"], device)
    return out
