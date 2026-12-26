import os
import sys

import numpy as np
import torch

here = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(here, "..", "src"))
from m2_models import build_model, count_params
from train import augment, build_optimizer, load_config, train


def test_model_shapes_and_sizes():
    x = torch.rand(2, 3, 64, 64)
    for name in ("resnet_small", "supervised_baseline"):
        assert build_model({"name": name})(x).shape == (2, 10)
    assert count_params(build_model({"name": "supervised_baseline"})) == 2791338
    resnet = count_params(build_model({"name": "resnet_small"}))
    assert 2.7e6 < resnet < 2.9e6


def test_augment_keeps_shape_and_range():
    x = torch.rand(4, 3, 64, 64)
    y = augment(x, {"crop_pad": 4, "hflip": True, "jitter": 0.1})
    assert y.shape == x.shape and y.min() >= 0 and y.max() <= 1
    assert torch.equal(augment(x, {"hflip": False}), x)


def test_every_optimizer_builds():
    p = [torch.nn.Parameter(torch.zeros(2))]
    for name in ("sgd_nesterov", "rmsprop", "adam", "nadam", "adamw"):
        build_optimizer(p, {"name": name, "lr": "1e-3"})


def test_short_run_writes_record(tmp_path):
    arrays = {}
    for split in ("train", "val", "test"):
        arrays[f"X_{split}"] = np.zeros((20, 64, 64, 3), dtype=np.uint8)
        arrays[f"y_{split}"] = np.arange(20) % 10
    np.savez(tmp_path / "d.npz", **arrays)
    cfg = load_config(os.path.join(here, "..", "configs", "resnet_small.yaml"),
                      ["model.width=4", "train.max_steps=4",
                       "train.eval_every=2", "train.batch_size=10"])
    out = train(cfg, "t", "test", tmp_path / "d.npz", tmp_path / "ck",
                device="cpu", out_dir=tmp_path / "runs",
                table=tmp_path / "c.csv")
    assert out["status"] == "done"
    assert [r["step"] for r in out["metrics"]["history"]] == [2, 4]
    assert (tmp_path / "ck" / "t_best.pt").exists()
