from pathlib import Path
import sys

import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src")
)

from custom_adamw import CustomAdamW


def test_custom_adamw_matches_torch():
    torch.manual_seed(42)

    initial = torch.randn(100, 20)

    p_custom = torch.nn.Parameter(initial.clone())
    p_torch = torch.nn.Parameter(initial.clone())

    kwargs = {
        "lr": 0.001,
        "betas": (0.9, 0.999),
        "eps": 1e-8,
        "weight_decay": 0.00001,
    }

    custom = CustomAdamW([p_custom], **kwargs)
    reference = torch.optim.AdamW([p_torch], **kwargs)

    max_difference = 0.0

    for _ in range(100):
        gradient = torch.randn_like(p_custom)

        p_custom.grad = gradient.clone()
        p_torch.grad = gradient.clone()

        custom.step()
        reference.step()

        difference = (p_custom - p_torch).abs().max().item()
        max_difference = max(max_difference, difference)

    assert max_difference < 1e-6
