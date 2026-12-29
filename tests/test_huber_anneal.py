"""``huber_delta_<term>_start``: a Huber loss that starts wide and narrows to its final width during training."""
import math

import pytest
import torch
from ase.io import write

import train as T
from test_train_foundation import _config, _frames

HUBER = {"loss_type": "huber", "huber_delta_energy": 0.01, "huber_delta_force": 0.01, "huber_delta_stress": 0.01}


def train(tmp_path, monkeypatch, name="a", **over):
    """Trains and returns the widths and weights of every step, the validation losses and the final weights."""
    folder = tmp_path / name
    folder.mkdir(exist_ok=True)
    write(folder / "train.extxyz", _frames(12, seed=6))
    write(folder / "valid.extxyz", _frames(4, seed=9))
    steps, seen, inner, save = [], {}, T._batched_train_step, T.save_checkpoint

    def recorded(model, items, device, temperature, w_e, w_f, w_s, *args, **kwargs):
        steps.append({**kwargs["huber"], "w": (w_e, w_f, w_s)})
        return inner(model, items, device, temperature, w_e, w_f, w_s, *args, **kwargs)

    def saved(path, epoch, model, *args, **kwargs):
        seen["state"] = {k: v.detach().clone() for k, v in model.state_dict().items()}
        return save(path, epoch, model, *args, **kwargs)

    monkeypatch.setattr(T, "_batched_train_step", recorded)
    monkeypatch.setattr(T, "save_checkpoint", saved)
    config = _config(folder, train_file=str(folder / "train.extxyz"), valid_file=str(folder / "valid.extxyz"), **{**HUBER, **over})
    T.main(["--config", str(config)])
    monkeypatch.setattr(T, "_batched_train_step", inner)
    monkeypatch.setattr(T, "save_checkpoint", save)
    return steps, seen["state"]


def test_the_width_falls_geometrically_and_the_slope_of_large_errors_stays():
    final = {"energy": 0.01, "force": 0.02, "stress": 0.03}
    x = torch.tensor([5.0], dtype=torch.float64, requires_grad=True)
    for progress, width in ((0.0, 2.0), (0.5, 0.2), (1.0, 0.02), (1.7, 0.02), (-0.1, 2.0)):
        now, factor = T.annealed_huber(final, {"force": 2.0}, progress)
        assert now["force"] == pytest.approx(width, rel=1e-12)
        slope = torch.autograd.grad(factor["force"] * T.penalty(x, now["force"]).sum(), x)[0]
        assert float(slope) == pytest.approx(2 * 0.02, rel=1e-12)
        assert {k: (now[k], factor[k]) for k in ("energy", "stress")} == {"energy": (0.01, 1.0), "stress": (0.03, 1.0)}


def test_a_wide_loss_lets_the_amplitude_follow_the_correlation():
    """The reason for the option.  Many labels near zero, a prediction that points the right way a little more often than
    not: the narrow loss wants it scaled down to about its width, the wide one wants its full amplitude."""
    g = torch.Generator().manual_seed(0)
    y = torch.where(torch.rand(20000, generator=g) < 0.5, 0.004, 0.3) * torch.randn(20000, generator=g)
    f = 0.3 * y + 0.1 * torch.randn(20000, generator=g)
    scale = torch.linspace(0, 3, 301)
    best = lambda d: float(scale[torch.stack([T.penalty(s * f - y, d).mean() for s in scale]).argmin()])
    assert best(1.0) > 3 * best(0.01)


def test_training_goes_from_the_first_width_to_the_final_one(tmp_path, monkeypatch):
    steps, _ = train(tmp_path, monkeypatch, epochs=3, huber_delta_force_start=1.0, forces_weight=7.0)
    n = len(steps)
    widths = [s["force"] for s in steps]
    assert n >= 6 and widths[0] == pytest.approx(1.0)
    ratios = [b / a for a, b in zip(widths, widths[1:])]
    assert max(ratios) - min(ratios) < 1e-9 and ratios[0] < 1.0          # geometric
    assert widths[-1] * ratios[0] == pytest.approx(0.01, rel=1e-6)        # one step later it would be the final width
    assert all(s["w"][1] * s["force"] == pytest.approx(7.0 * 0.01) for s in steps)
    assert all(s["energy"] == s["stress"] == 0.01 for s in steps)


def test_it_can_end_before_the_training_does(tmp_path, monkeypatch):
    steps, _ = train(tmp_path, monkeypatch, epochs=4, huber_delta_force_start=0.5, huber_delta_stress_start=0.1, huber_anneal_epochs=2)
    half = len(steps) // 2
    assert all(s["force"] > 0.01 and s["stress"] > 0.01 for s in steps[:half])
    assert all(s["force"] == pytest.approx(0.01) and s["stress"] == pytest.approx(0.01) for s in steps[half:])


def test_the_validation_loss_keeps_the_final_width(tmp_path, monkeypatch):
    """Runs with and without the option are judged, and their best model chosen, by the same number."""
    used, penalty, step = {True: set(), False: set()}, T.penalty, T._batched_train_step
    training = [False]

    def recorded(residual, delta=None):
        used[training[0]].add(delta)
        return penalty(residual, delta)

    def marked(*args, **kwargs):
        training[0] = True
        try:
            return step(*args, **kwargs)
        finally:
            training[0] = False

    monkeypatch.setattr(T, "penalty", recorded)
    monkeypatch.setattr(T, "_batched_train_step", marked)
    train(tmp_path, monkeypatch, epochs=2, huber_delta_force_start=1.0, huber_delta_energy_start=0.5)
    assert used[False] == {0.01} and len(used[True]) > 4


def test_without_the_option_nothing_changes(tmp_path, monkeypatch):
    plain, a = train(tmp_path, monkeypatch, "a", epochs=2)
    same, b = train(tmp_path, monkeypatch, "b", epochs=2, huber_delta_force_start=0.01)
    assert plain == same and all(s["force"] == 0.01 for s in plain)
    assert all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("bad, message", [
    ({"huber_delta_force_start": 0.001}, "at least"),
    ({"huber_delta_force_start": math.nan}, "at least"),
    ({"huber_delta_energy_start": 1.0, "huber_anneal_epochs": 0}, "huber_anneal_epochs"),
    ({"huber_delta_stress_start": 1.0, "loss_type": "mse"}, "loss_type"),
])
def test_mistakes_are_refused(tmp_path, monkeypatch, bad, message):
    with pytest.raises(ValueError, match=message):
        train(tmp_path, monkeypatch, epochs=1, **bad)
