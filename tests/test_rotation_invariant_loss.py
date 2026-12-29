"""``rotation_invariant_loss: true``: a training objective that does not know how a structure is oriented in space.

The energy model is exactly invariant.  The published loss, Eq. (37), is not: its Huber penalty acts on every Cartesian
component of a force on its own, so one and the same error costs up to sqrt(3) times more along a cube diagonal than along
an axis, and its stress term counts the shear components xy, xz, yz once although they occur twice in the tensor.
The option penalises lengths instead: ``|dF_i|`` of an atom's force error and the Frobenius norm of the stress error.
"""
import numpy as np
import pytest
import torch
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write
from ase.stress import full_3x3_to_voigt_6_stress, voigt_6_to_full_3x3_stress
from scipy.spatial.transform import Rotation

import train as T
from test_train_foundation import MODEL_KWARGS, _config, _frames

HUBER = {"energy": 1e-2, "force": 1e-2, "stress": 1e-3}


@pytest.fixture
def double():
    before = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(before)


def turned(atoms, R):
    """The same structure and labels in a rotated frame."""
    out = atoms.copy()
    out.set_cell(atoms.cell.array @ R.T)
    out.positions = atoms.positions @ R.T
    stress = R @ voigt_6_to_full_3x3_stress(atoms.get_stress()) @ R.T
    out.calc = SinglePointCalculator(out, energy=atoms.get_potential_energy(), forces=atoms.get_forces() @ R.T,
                                     stress=full_3x3_to_voigt_6_stress(stress))
    return out


def step(frames, huber, invariant):
    """Loss and parameter gradients of one training step in float64."""
    data = T.AtomisticDataset(frames, 4.0, dtype=torch.float64)
    torch.manual_seed(0)
    model = T.TransformersACE(**MODEL_KWARGS)
    loss = T._batched_train_step(
        model, [data[k] for k in range(len(data))], "cpu", 1.0, 1.0, 10.0, 100.0, 0.0, 0.0,
        lambda z: torch.zeros((), dtype=torch.float64), T.MetricTracker(), torch.cuda.amp.GradScaler(enabled=False),
        len(frames), huber=huber, rotation_invariant=invariant)
    return float(loss), torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])


@pytest.mark.parametrize("huber", (None, HUBER), ids=("squared", "huber"))
def test_loss_and_gradients_are_the_same_in_every_orientation(double, huber):
    frames, change = _frames(3), {}
    R = Rotation.from_euler("xyz", (31, 47, 12), degrees=True).as_matrix()
    for invariant in (True, False):
        (loss, gradient), (loss_r, gradient_r) = (step(f, huber, invariant) for f in (frames, [turned(a, R) for a in frames]))
        change[invariant] = (abs(loss_r - loss) / loss, float((gradient_r - gradient).norm() / gradient.norm()))
    assert max(change[True]) < 1e-9
    # the published loss, for comparison: with squared errors only the stress term, small here, depends on the frame
    assert min(change[False]) > (1e-4 if huber else 1e-6)


def test_the_terms_are_lengths(double):
    generator = torch.Generator().manual_seed(1)
    dF = torch.randn(50, 3, generator=generator) * torch.logspace(-4, 1, 50)[:, None]
    dS = torch.randn(20, 3, 3, generator=generator) * torch.logspace(-5, 0, 20)[:, None, None]
    dS = (dS + dS.transpose(1, 2)) / 2
    force, stress = T.force_penalties(dF, 0.01, True), T.stress_penalties(dS, 0.001, True)
    for k in range(50):
        length = float(np.sqrt(sum(float(x) ** 2 for x in dF[k])))
        assert float(force[k]) == pytest.approx(length ** 2 if length <= 0.01 else 0.02 * length - 1e-4, rel=1e-12)
    for k in range(20):
        length = float(np.sqrt(sum(float(x) ** 2 for x in dS[k].flatten())))
        assert float(stress[k]) == pytest.approx(length ** 2 if length <= 0.001 else 0.002 * length - 1e-6, rel=1e-12)
    # small force errors: the published squared error; a pressure error: the published squared error too
    small = 1e-3 * torch.randn(10, 3, generator=generator)
    assert torch.allclose(T.force_penalties(small, 0.01, True), T.force_penalties(small, 0.01, False), rtol=1e-12, atol=0)
    pressure = 1e-4 * torch.eye(3)[None]
    assert torch.allclose(T.stress_penalties(pressure, None, True), T.stress_penalties(pressure, None, False), rtol=1e-12, atol=0)


def test_the_published_terms_are_unchanged(double):
    generator = torch.Generator().manual_seed(2)
    dF, dS = torch.randn(9, 3, generator=generator), torch.randn(4, 3, 3, generator=generator)
    for delta in (None, 0.3):
        assert torch.equal(T.force_penalties(dF, delta, False), T.penalty(dF, delta).sum(dim=1))
        assert torch.equal(T.stress_penalties(dS, delta, False),
                           T.penalty(dS, delta).flatten(1)[:, [0, 4, 8, 5, 2, 1]].sum(dim=1))


@pytest.mark.parametrize("delta", (None, 0.01))
def test_the_gradient_is_finite_where_the_error_is_zero_and_continuous_at_the_width(double, delta):
    dF = torch.zeros(2, 3, requires_grad=True)
    dS = torch.zeros(1, 3, 3, requires_grad=True)
    gradients = torch.autograd.grad(T.force_penalties(dF, delta, True).sum() + T.stress_penalties(dS, delta, True).sum(), (dF, dS))
    assert all((g == 0).all() for g in gradients)
    if delta is not None:
        direction = torch.tensor([[0.6, 0.0, 0.8]])
        for side in (1 - 1e-10, 1 + 1e-10):
            x = (direction * delta * side).requires_grad_(True)
            gradient, = torch.autograd.grad(T.force_penalties(x, delta, True).sum(), x)
            assert torch.allclose(gradient, 2 * delta * direction, rtol=1e-8, atol=1e-15)


def test_validation_uses_the_same_loss(tmp_path):
    """The logged validation loss of the saved weights, recomputed frame by frame from its definition."""
    frames = _frames(18, seed=6)
    write(tmp_path / "train.extxyz", frames)
    history = T.main(["--config", str(_config(
        tmp_path, train_file=str(tmp_path / "train.extxyz"), loss_type="huber", huber_delta_energy=0.01,
        huber_delta_force=0.05, huber_delta_stress=0.001, rotation_invariant_loss=True))])
    checkpoint = torch.load(tmp_path / "model.pt", map_location="cpu", weights_only=False)
    config, best = checkpoint["config"], int(np.argmin(history["val_loss"]))
    _codes, inverse = np.unique([a.info["material_id"] for a in frames], return_inverse=True)
    _train, valid = T.split_by_group(inverse, val_fraction=0.25, seed=3)
    model = T.TransformersACE(**MODEL_KWARGS)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    import yaml
    settings = yaml.safe_load((tmp_path / "config.yaml").read_text()) if (tmp_path / "config.yaml").exists() else {}
    w_e, w_f, w_s = (float(settings.get(f"{k}_weight", d)) for k, d in (("energy", 1.0), ("forces", 10.0), ("stress", 0.0)))
    huber = lambda length, d: length ** 2 if length <= d else 2 * d * length - d * d
    total, data = 0.0, T.AtomisticDataset([frames[i] for i in valid], 4.0)
    for item in data:
        energy, forces, stress, _ = model(item, training=False, compute_stress=True)
        n = len(item["z"])
        base = sum(float(config["atomic_energies"][int(z)]) for z in item["z"])
        total += w_e * huber(abs(float(energy) - (float(item["t_E"]) - base)) / n, 0.01)
        total += w_f * sum(huber(float(v.norm()), 0.05) for v in (forces.detach() - item["t_F"])) / (3 * n)
        total += w_s * huber(float((stress.detach() - item["t_S"]).norm()), 0.001) / 6
    assert w_s > 0.0
    assert history["val_loss"][best] == pytest.approx(total / len(data), rel=1e-4)


def test_the_option_needs_batched_graphs(tmp_path):
    write(tmp_path / "train.extxyz", _frames(8))
    with pytest.raises(ValueError, match="rotation_invariant_loss"):
        T.main(["--config", str(_config(tmp_path, train_file=str(tmp_path / "train.extxyz"), batched_graphs=False,
                                        rotation_invariant_loss=True))])
