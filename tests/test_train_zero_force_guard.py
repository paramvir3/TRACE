"""A training that learned nothing must not look like a result (the MPtrj attention ablation of 2026-12-22 did).

``train.py`` prints the errors a model would have that predicts zero force on every atom, and stops a run whose model
does exactly that: its readout is saturated, every gradient is zero, and no further step can bring it back.
"""
import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import bulk
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write

import train as T
from test_train_foundation import _config, _frames


def batch(seed=0, sizes=(3, 1, 4)):
    g = torch.Generator().manual_seed(seed)
    n = torch.tensor(sizes)
    total, b = int(n.sum()), torch.repeat_interleave(torch.arange(len(sizes)), n)
    draw = lambda *shape: torch.randn(*shape, generator=g, dtype=torch.float64)
    return dict(p_E=draw(len(sizes)), p_F=draw(total, 3), p_S=draw(len(sizes), 3, 3), t_E=draw(len(sizes)),
                t_F=draw(total, 3), t_S=draw(len(sizes), 3, 3), stress_mask=torch.ones(len(sizes)), batch=b, n_atoms=n)


def by_hand(data):
    """Root of the mean over structures of the mean square DFT force, and the same for the absolute value."""
    parts = [data["t_F"][data["batch"] == b] for b in range(len(data["n_atoms"]))]
    return (np.sqrt(np.mean([float((f ** 2).mean()) for f in parts])), np.mean([float(f.abs().mean()) for f in parts]))


def test_zero_force_errors_are_those_of_a_zero_prediction():
    data = batch()
    tracker, zero = T.MetricTracker(), T.MetricTracker()
    tracker.update_batched(**data)
    zero.update_batched(**{**data, "p_F": torch.zeros_like(data["p_F"])})
    rmse, mae, _dead = tracker.zero_force()
    assert (rmse, mae) == pytest.approx(by_hand(data), rel=1e-12)
    metrics = zero.get_metrics()
    assert (rmse, mae) == pytest.approx((metrics[1], metrics[4]), rel=1e-12)


def test_the_two_update_paths_and_the_merge_agree():
    whole, single, merged = T.MetricTracker(), T.MetricTracker(), T.MetricTracker()
    for seed in range(3):
        data = batch(seed)
        whole.update_batched(**data)
        part = T.MetricTracker()
        part.update_batched(**data)
        merged.merge(part.state())
        for b, n in enumerate(data["n_atoms"].tolist()):
            rows = data["batch"] == b
            single.update(data["p_E"][b], data["p_F"][rows], data["p_S"][b], data["t_E"][b], data["t_F"][rows], data["t_S"][b], True, n)
    assert single.zero_force() == pytest.approx(whole.zero_force(), rel=1e-12)
    assert merged.zero_force() == pytest.approx(whole.zero_force(), rel=1e-12)


def test_the_dead_share_counts_only_structures_that_have_forces():
    data = batch(sizes=(3, 2, 4, 2))
    data["p_F"][data["batch"] == 0] = 1.0e-9          # flat although DFT has forces: dead
    data["p_F"][data["batch"] == 3] = 0.0             # flat where DFT is zero too, by symmetry: not dead
    data["t_F"][data["batch"] == 3] = 0.0
    tracker = T.MetricTracker()
    tracker.update_batched(**data)
    assert tracker.zero_force()[2] == pytest.approx(1.0 / 3.0)
    data["p_F"][:] = 0.0
    tracker = T.MetricTracker()
    tracker.update_batched(**data)
    assert tracker.zero_force()[2] == 1.0
    data["t_F"][:] = 0.0                              # nothing but perfect crystals: nothing to judge
    tracker = T.MetricTracker()
    tracker.update_batched(**data)
    assert tracker.zero_force() == (0.0, 0.0, 0.0)


def kill_readout(monkeypatch, atoms_per_batch=None):
    """Every model this run builds starts with a saturated readout."""
    build = T.TransformersACE

    def dead(**kwargs):
        model = build(**kwargs)
        with torch.no_grad():
            model.readout[0].weight.zero_()
            model.readout[0].bias.fill_(-200.0)
        return model

    monkeypatch.setattr(T, "TransformersACE", dead)


@pytest.mark.parametrize("batched", [True, False])
def test_a_dead_run_stops(tmp_path, monkeypatch, capsys, batched):
    write(tmp_path / "train.extxyz", _frames(18, seed=6))
    kill_readout(monkeypatch)
    with pytest.raises(RuntimeError, match="zero force on every"):
        T.main(["--config", str(_config(tmp_path, train_file=str(tmp_path / "train.extxyz"), batched_graphs=batched))])
    assert "zero force" in capsys.readouterr().out.lower()


def test_a_live_run_prints_the_reference_and_keeps_it(tmp_path, capsys):
    write(tmp_path / "train.extxyz", _frames(18, seed=6))
    history = T.main(["--config", str(_config(tmp_path, train_file=str(tmp_path / "train.extxyz")))])
    out = capsys.readouterr().out
    assert out.count("Zero force on every validation atom would score") == 1
    reference = history["val_zero_force_rmse"]
    assert len(reference) == 3 and len(set(reference)) == 1 and 0.25 < reference[0] < 0.35    # drawn with sigma 0.3


def test_perfect_crystals_do_not_stop_a_run(tmp_path):
    """Volume scans of perfect crystals have no forces, in DFT and in any model."""
    frames = []
    for k in range(12):
        a = bulk("NaCl", "rocksalt", a=5.3 + 0.05 * k)
        a.calc = SinglePointCalculator(a, energy=-6.6 + 0.01 * k, forces=np.zeros((len(a), 3)), stress=np.full(6, 0.001 * k))
        a.info["material_id"] = f"mp-{k // 2}"
        frames.append(a)
    write(tmp_path / "train.extxyz", frames)
    history = T.main(["--config", str(_config(tmp_path, train_file=str(tmp_path / "train.extxyz")))])
    assert history["val_zero_force_rmse"] == [0.0] * 3
