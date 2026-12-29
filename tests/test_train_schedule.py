"""The per-step learning-rate schedule: it counts optimiser steps, so it ends where the run ends, also with gradient
accumulation (which a data-parallel run always uses), and its warm-up can be given in steps."""
import numpy as np
import pytest
import torch
from ase.io import write

import train as T
from test_train_foundation import _config, _frames

LR, LR_MIN = 5.0e-3, 1.0e-5


def rates(tmp_path, monkeypatch, frames=18, **over):
    """The learning rate of every optimiser step of a small run, and the one it is left with."""
    write(tmp_path / "train.extxyz", _frames(frames, seed=6))
    used, build = [], T.build_optimizer

    def recorded(model, config):
        optimizer = build(model, config)
        optimizer.register_step_pre_hook(lambda o, args, kwargs: used.append(o.param_groups[0]["lr"]))
        return optimizer

    monkeypatch.setattr(T, "build_optimizer", recorded)
    T.main(["--config", str(_config(tmp_path, train_file=str(tmp_path / "train.extxyz"), epochs=4, batch_size=2,
                                    learning_rate=LR, lr_min=LR_MIN, lr_scheduler_interval="step",
                                    save_last_checkpoint=True, **over))])
    last = torch.load(tmp_path / "model_last.pt", map_location="cpu", weights_only=False)
    return np.array(used), last["optimizer_state_dict"]["param_groups"][0]["lr"]


@pytest.mark.parametrize("accum", [1, 2, 3])
def test_the_cosine_ends_with_the_run(tmp_path, monkeypatch, accum):
    used, left = rates(tmp_path, monkeypatch, grad_accum_steps=accum)
    assert len(used) % 4 == 0 and used[0] == LR and (np.diff(used) < 0).all()
    assert left == pytest.approx(LR_MIN, rel=1e-6)
    n = len(used)
    expected = LR_MIN + 0.5 * (LR - LR_MIN) * (1.0 + np.cos(np.pi * np.arange(n) / n))
    assert np.allclose(used, expected, rtol=1e-9)


def test_warm_up_in_steps(tmp_path, monkeypatch):
    used, left = rates(tmp_path, monkeypatch, lr_warmup_steps=5, lr_warmup_start_factor=0.1)
    assert np.allclose(used[:6], LR * np.linspace(0.1, 1.0, 6), rtol=1e-9)
    assert used.argmax() == 5 and (np.diff(used[5:]) < 0).all()
    assert left == pytest.approx(LR_MIN, rel=1e-6)


def test_warm_up_mistakes_are_refused(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="lr_warmup_steps"):
        rates(tmp_path, monkeypatch, lr_warmup_steps=5, lr_warmup_epochs=1)
    with pytest.raises(ValueError, match="lr_warmup_steps"):
        rates(tmp_path, monkeypatch, lr_warmup_steps=-1)
