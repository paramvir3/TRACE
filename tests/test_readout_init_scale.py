"""``readout_init_scale``: a fresh model starts near zero energy and force instead of at random ones."""
import pytest
import torch
from ase.io import write

import train as T
from test_train_foundation import _config, _frames


def start(tmp_path, monkeypatch, **over):
    """The model a run starts training with."""
    write(tmp_path / "train.extxyz", _frames(12, seed=6))
    seen, build = {}, T.build_optimizer

    def recorded(model, config):
        seen.setdefault("state", {k: v.detach().clone() for k, v in model.state_dict().items()})
        return build(model, config)

    monkeypatch.setattr(T, "build_optimizer", recorded)
    T.main(["--config", str(_config(tmp_path, train_file=str(tmp_path / "train.extxyz"), epochs=1, **over))])
    return seen["state"]


def test_only_the_last_readout_layer_is_scaled(tmp_path, monkeypatch):
    plain, scaled = (start(tmp_path, monkeypatch, **over) for over in ({}, {"readout_init_scale": 0.1}))
    assert plain.keys() == scaled.keys()
    for name in plain:
        factor = 0.1 if name.startswith("readout.2.") else 1.0
        assert torch.allclose(scaled[name], factor * plain[name], rtol=1e-6, atol=0.0), name


def test_energies_and_forces_scale_with_it(tmp_path, monkeypatch):
    from test_train_foundation import MODEL_KWARGS

    item = T.AtomisticDataset(_frames(1, seed=2), 4.0)[0]
    out = []
    for over in ({}, {"readout_init_scale": 0.05}):
        model = T.TransformersACE(**MODEL_KWARGS)
        model.load_state_dict(start(tmp_path, monkeypatch, **over))
        E, F, _, _ = model.eval()(dict(item), training=False, compute_stress=False)
        out.append((float(E), F.detach()))
    assert out[1][0] == pytest.approx(0.05 * out[0][0], rel=1e-4)
    assert torch.allclose(out[1][1], 0.05 * out[0][1], rtol=1e-3, atol=1e-7) and out[0][1].abs().max() > 1e-3


@pytest.mark.parametrize("bad", [-0.1, float("nan"), "small"])
def test_mistakes_are_refused(tmp_path, monkeypatch, bad):
    with pytest.raises(ValueError, match="readout_init_scale"):
        start(tmp_path, monkeypatch, readout_init_scale=bad)
