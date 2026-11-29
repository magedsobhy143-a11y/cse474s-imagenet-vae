import os
import sys

import torch

here = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(here, "..", "src"))
from common import RunRecord, save_ckpt, load_ckpt


def test_checkpoint_roundtrip(tmp_path):
    m = torch.nn.Linear(4, 2)
    o = torch.optim.Adam(m.parameters())
    save_ckpt(tmp_path / "c.pt", m, o, epoch=3, step=30)
    m2 = torch.nn.Linear(4, 2)
    o2 = torch.optim.Adam(m2.parameters())
    e, s, _ = load_ckpt(tmp_path / "c.pt", m2, o2, device="cpu")
    assert (e, s) == (3, 30)
    same = [torch.equal(a, b)
            for a, b in zip(m.parameters(), m2.parameters())]
    assert all(same)


def test_missing_ckpt_starts_fresh(tmp_path):
    m = torch.nn.Linear(4, 2)
    o = torch.optim.Adam(m.parameters())
    out = load_ckpt(tmp_path / "nope.pt", m, o, device="cpu")
    assert out == (0, 0, {})


def test_run_record_accumulates_sessions(tmp_path):
    r = RunRecord("r1", "tester", {"lr": 1e-3}, 0, out_dir=tmp_path)
    r.finish(val_acc=0.5)
    r2 = RunRecord("r1", "tester", {"lr": 1e-3}, 0, out_dir=tmp_path)
    assert r2.d["sessions"] == 2
    assert r2.d["metrics"]["val_acc"] == 0.5
