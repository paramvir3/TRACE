"""A run that is stopped and resumed is the run that was not stopped: same weights, same average, same best model."""
import json

import numpy as np
import pytest
import torch
from ase.io import write

import train as T
from test_train_foundation import _config, _frames

RESUME = dict(resume_load_optimizer=True, resume_load_scheduler=True)


def weights(path, key="model_state_dict"):
    return torch.load(path, map_location="cpu", weights_only=False)[key]


def same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


@pytest.fixture
def data(tmp_path):
    write(tmp_path / "train.extxyz", _frames(18, seed=6))
    return str(tmp_path / "train.extxyz")


def test_a_resumed_run_equals_the_uninterrupted_one(tmp_path, data):
    """Muon with my step rule, cosine per step, weight average, dropout, the orientation-independent Huber loss."""
    options = dict(train_file=data, optimizer="muon", muon_learning_rate=5e-3, lr_scaling="initial_size", ema_decay=0.9,
                   lr_scheduler_interval="step", lr_scheduler_t_max=3, max_atoms_per_batch=40, attention_dropout=0.1,
                   architecture_version=5, attention_score="bounded", loss_type="huber", rotation_invariant_loss=True,
                   huber_delta_energy=0.01, huber_delta_force=0.015, huber_delta_stress=0.015, save_last_checkpoint=True)
    (tmp_path / "whole").mkdir(), (tmp_path / "parts").mkdir()
    whole = T.main(["--config", str(_config(tmp_path / "whole", epochs=3, **options))])
    parts = []
    for epochs in (1, 2, 3):
        resume = {} if epochs == 1 else dict(resume_from=str(tmp_path / "parts/model_last.pt"), **RESUME)
        parts.append(T.main(["--config", str(_config(tmp_path / "parts", epochs=epochs, **options, **resume))]))
    for key in ("model_state_dict", "raw_model_state_dict"):
        assert same(weights(tmp_path / "whole/model_last.pt", key), weights(tmp_path / "parts/model_last.pt", key))
    assert whole["val_loss"] == [h["val_loss"][-1] for h in parts]
    assert same(weights(tmp_path / "whole/model.pt"), weights(tmp_path / "parts/model.pt"))


def test_a_resumed_run_does_not_overwrite_its_best_model_with_a_worse_one(tmp_path, data):
    first = T.main(["--config", str(_config(tmp_path, train_file=data, epochs=2, save_last_checkpoint=True))])
    best = weights(tmp_path / "model.pt")
    # a learning rate that spoils the model
    options = dict(train_file=data, epochs=4, save_last_checkpoint=True, resume_from=str(tmp_path / "model_last.pt"))
    second = T.main(["--config", str(_config(tmp_path, learning_rate=3.0, **options))])
    assert min(second["val_loss"]) > min(first["val_loss"])                  # it did get worse
    assert same(weights(tmp_path / "model.pt"), best)
    # another run that starts from the same checkpoint has its own best model
    (tmp_path / "other").mkdir()
    T.main(["--config", str(_config(tmp_path / "other", learning_rate=3.0, **options))])
    assert (tmp_path / "other/model.pt").exists() and not same(weights(tmp_path / "other/model.pt"), best)


def test_early_stopping_counts_on_after_a_resume(tmp_path, data):
    options = dict(train_file=data, save_last_checkpoint=True, early_stopping_patience=2, early_stopping_min_epoch=1)
    T.main(["--config", str(_config(tmp_path, epochs=2, **options))])
    spoiled = dict(learning_rate=3.0, resume_from=str(tmp_path / "model_last.pt"))
    one = T.main(["--config", str(_config(tmp_path, epochs=3, **options, **spoiled))])
    two = T.main(["--config", str(_config(tmp_path, epochs=9, **options, **spoiled))])
    assert one["epoch"] == [3] and two["epoch"] == [4]                       # two epochs without improvement, then the end
    again = T.main(["--config", str(_config(tmp_path, epochs=9, **options, **{**spoiled, "resume_from": str(tmp_path / "model_last.pt")}))])
    assert again["epoch"] == []                                              # and it stays ended


def test_a_run_in_pieces_keeps_the_schedules_of_the_whole(tmp_path, data):
    """``stop_after_epoch``: temperature, loss widths and learning rate depend on the number of epochs of the whole run."""
    options = dict(train_file=data, epochs=3, attention_dropout=0.1, max_atoms_per_batch=40, save_last_checkpoint=True,
                   lr_scheduler_interval="step", loss_type="huber", huber_delta_energy=0.01, huber_delta_force=0.01,
                   huber_delta_stress=0.01, huber_delta_force_start=1.0, temperature_scale_start=1.3, temperature_scale_epochs=2)
    (tmp_path / "whole").mkdir(), (tmp_path / "parts").mkdir()
    whole, found = T.main(["--config", str(_config(tmp_path / "whole", **options))]), []
    for stop in (1, 2, 3):
        resume = {} if stop == 1 else dict(resume_from=str(tmp_path / "parts/model_last.pt"), **RESUME)
        found += T.main(["--config", str(_config(tmp_path / "parts", stop_after_epoch=stop, **options, **resume))])["val_loss"]
    assert found == whole["val_loss"] and len(found) == 3
    assert same(weights(tmp_path / "whole/model_last.pt"), weights(tmp_path / "parts/model_last.pt"))
    with pytest.raises(ValueError, match="stop_after_epoch"):
        T.main(["--config", str(_config(tmp_path / "parts", stop_after_epoch=4, **options))])
