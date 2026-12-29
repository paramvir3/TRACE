"""The strictly local attention weights are their formula, for every size of the logits and in the model's precision.

    alpha_e = f_e exp(s_e) / (1 + sum over the bonds e' of the same atom of f_e' exp(s_e'))

``f`` is the C2 cutoff function and ``s`` the logit; the 1 is the null channel.  Trained models reach logits of 60 and
more, and a bond that is about to leave the cutoff has ``f`` near 1e-16.  Both together are ordinary input.
"""
import math

import numpy as np
import pytest
import torch

import flashace.model as model_module
from flashace.model import TransformersACE, _fixed_token_cutoff_softmax, _segment_cutoff_softmax

SOFTMAXES = [_segment_cutoff_softmax, _fixed_token_cutoff_softmax]
EPS32 = torch.finfo(torch.float32).eps


def formula(logits, index, cutoff):
    """The definition, bond by bond, with 60 digits."""
    mpmath = pytest.importorskip("mpmath")
    with mpmath.workdps(60):
        weight = [[mpmath.mpf(float(f)) * mpmath.exp(mpmath.mpf(float(s))) for s in row]
                  for row, f in zip(logits, cutoff)]
        out = [[float(w / (1 + mpmath.fsum(weight[k][h] for k in range(len(index)) if index[k] == index[e])))
                for h, w in enumerate(row)] for e, row in enumerate(weight)]
    return torch.tensor(out, dtype=torch.float64)


def bonds(dtype, largest=5.0, seed=0, n_bonds=60, atoms=5, heads=3):
    rng = np.random.default_rng(seed)
    logits = torch.tensor(rng.uniform(-largest, largest, (n_bonds, heads)), dtype=dtype)
    cutoff = torch.tensor(rng.uniform(0.0, 1.0, n_bonds) ** 3, dtype=dtype)
    return logits, torch.tensor(rng.integers(0, atoms, n_bonds)), cutoff, atoms


@pytest.mark.parametrize("softmax", SOFTMAXES)
def test_double_precision_input_gives_double_precision_weights(softmax):
    logits, index, cutoff, atoms = bonds(torch.float64)
    error = (softmax(logits, index, cutoff, atoms) - formula(logits, index, cutoff)).abs().max().item()
    assert error < 1e-14


@pytest.mark.parametrize("softmax", SOFTMAXES)
@pytest.mark.parametrize("top", [10.0, 30.0, 60.0, 300.0, 1000.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_a_strongly_attended_bond_at_the_cutoff_does_not_spoil_the_others(softmax, top, dtype):
    # The bond with the largest logit is leaving: f = 1e-16.  Its weight may be anything from 0 to 1, by the formula.
    logits = torch.tensor([[top], [0.5], [-0.3], [0.1]], dtype=dtype)
    cutoff = torch.tensor([1e-16, 0.9, 0.8, 0.7], dtype=dtype)
    index = torch.zeros(4, dtype=torch.long)
    got, exact = softmax(logits, index, cutoff, 1).double(), formula(logits, index, cutoff)
    # the exponent carries the rounding error of the logit, so the relative error may grow with its size
    assert (got - exact).abs().max().item() < 8 * (1 + top) * torch.finfo(dtype).eps


@pytest.mark.parametrize("softmax", SOFTMAXES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_a_bond_exactly_at_the_cutoff_has_no_weight_and_finite_gradients(softmax, dtype):
    logits = torch.tensor([[900.0], [0.5], [-0.3]], dtype=dtype, requires_grad=True)
    cutoff = torch.tensor([0.0, 0.9, 0.8], dtype=dtype, requires_grad=True)
    index = torch.zeros(3, dtype=torch.long)
    alpha = softmax(logits, index, cutoff, 1)
    assert alpha[0].item() == 0.0
    assert alpha[1:].double().detach() == pytest.approx(formula(logits.detach(), index, cutoff.detach())[1:].numpy(), rel=1e-5)
    first = torch.autograd.grad((alpha * alpha).sum(), (logits, cutoff), create_graph=True)
    assert all(torch.isfinite(g).all() for g in first)
    second = torch.autograd.grad(sum((g * g).sum() for g in first), (logits, cutoff))
    assert all(torch.isfinite(g).all() for g in second)


@pytest.mark.parametrize("softmax", SOFTMAXES)
def test_first_and_second_derivatives(softmax):
    logits, index, cutoff, atoms = bonds(torch.float64, largest=3.0, n_bonds=12, atoms=2, heads=2)
    logits, cutoff = logits.requires_grad_(True), (cutoff + 0.05).requires_grad_(True)
    function = lambda s, f: softmax(s, index, f, atoms)
    assert torch.autograd.gradcheck(function, (logits, cutoff))
    assert torch.autograd.gradgradcheck(function, (logits, cutoff))


@pytest.mark.parametrize("softmax", SOFTMAXES)
def test_half_precision_input_is_computed_in_single_precision(softmax):
    logits, index, cutoff, atoms = bonds(torch.bfloat16)
    got = softmax(logits, index, cutoff, atoms)
    assert got.dtype == torch.bfloat16
    assert torch.equal(got, softmax(logits.float(), index, cutoff.float(), atoms).to(torch.bfloat16))


def published(logits, index, cutoff, num_nodes):
    """The weights as released (v0.1): single precision, centred on the largest logit whatever its cutoff factor."""
    s, expanded = logits.float(), index[:, None].expand(-1, logits.shape[-1])
    top = torch.zeros((num_nodes, logits.shape[-1])).scatter_reduce(0, expanded, s, reduce="amax", include_self=True)
    numerator = cutoff.float()[:, None] * torch.exp(s - top[index])
    denominator = torch.exp(-top).scatter_add(0, expanded, numerator)
    return (numerator / denominator[index].clamp_min(1e-12)).to(logits.dtype)


@pytest.mark.parametrize("softmax", SOFTMAXES)
def test_models_with_ordinary_logits_keep_their_released_weights(softmax):
    # Released single-precision models: logits between -10 and 10.  Same weights up to rounding of the exponent.
    logits, index, cutoff, atoms = bonds(torch.float32, largest=10.0, n_bonds=400, atoms=12)
    old, new = published(logits, index, cutoff, atoms).double(), softmax(logits, index, cutoff, atoms).double()
    assert ((new - old).abs() <= 8 * (1 + 20.0) * EPS32 * old).all()


def cluster(seed=0, n=10, box=4.4):
    rng, points = np.random.default_rng(seed), []
    while len(points) < n:
        x = rng.uniform(0, box, 3)
        if all(np.linalg.norm(x - y) > 1.5 for y in points):
            points.append(x)
    return torch.tensor(np.array(points)), torch.tensor(rng.integers(1, 40, n))


def energy_forces(model, positions, numbers, r_max=5.0):
    distance = torch.cdist(positions, positions)
    centre, neighbour = torch.nonzero((distance < r_max) & (distance > 0), as_tuple=True)
    data = {"z": numbers, "pos": positions.clone(), "edge_index": torch.stack([neighbour, centre]),
            "batch": torch.zeros(len(numbers), dtype=torch.long), "n_structures": 1, "cell": None, "edge_shift": None,
            "volume": None}
    energy, forces, *_ = model.forward_batched(data, training=False, compute_stress=False)
    return energy[0].item(), forces.detach()


def test_the_energy_of_a_double_precision_model_carries_no_single_precision_noise():
    """Forces against energy differences at steps where single-precision noise in the energy would show.

    An error of 1e-8 eV in the energy, divided by a step of 1e-5 A, is 1e-3 eV/A.
    """
    torch.manual_seed(0)
    model = TransformersACE(r_max=5.0, l_max=2, num_radial=8, hidden_dim=32, num_layers=1, correlation_channels=8,
                            attention_layer_scale_init=1.0).double().eval()
    positions, numbers = cluster()
    _, forces = energy_forces(model, positions, numbers)
    step, difference = 1e-5, []
    for axis in range(3):
        plus, minus = positions.clone(), positions.clone()
        plus[0, axis] += step
        minus[0, axis] -= step
        difference.append(-(energy_forces(model, plus, numbers)[0] - energy_forces(model, minus, numbers)[0]) / (2 * step))
    assert (torch.tensor(difference) - forces[0]).abs().max().item() < 1e-8


@pytest.mark.parametrize("strength", [0.0, 60.0])
def test_the_energy_is_continuous_when_a_strongly_attended_bond_leaves(strength):
    """A bond with a much larger logit than all others of its atom crosses the cutoff.

    The radial term of the logit is set to ``strength`` at the cutoff and to about 1 at the two short bonds.  Trained
    models had logits up to 74 at the cutoff.  1e-13 A inside it, f = 10 (1 - r/r_c)^3 is below 1e-39 and no such logit
    makes up for that: the energy must be the one without the bond.  The released weights divided by max(sum, 1e-12)
    after scaling by the largest logit alone, so the short bonds lost their weight as well.
    """
    torch.manual_seed(1)
    model = TransformersACE(r_max=5.0, l_max=2, num_radial=8, hidden_dim=32, num_layers=1, correlation_channels=8,
                            attention_layer_scale_init=1.0).double().eval()
    base = torch.tensor([[0.0, 0.0, 0.0], [1.7, 0.0, 0.0], [0.0, 1.9, 0.3]], dtype=torch.float64)
    block = model.layers[0]
    net = block.radial_bias
    with torch.no_grad():
        distance = torch.stack([torch.tensor(5.0, dtype=torch.float64), base[1].norm(), base[2].norm()])
        design = torch.cat([net[1](net[0](block.radial_basis(distance))), torch.ones(3, 1, dtype=torch.float64)], dim=1)
        target = torch.tensor([strength, 1.0, 1.0], dtype=torch.float64)[:, None].expand(-1, block.num_heads)
        solution = torch.linalg.lstsq(design, target).solution
        net[2].weight.copy_(solution[:-1].T)
        net[2].bias.copy_(solution[-1])
    above, keep = [], model_module._segment_cutoff_softmax

    def record(logits, index, cutoff, n):
        for e in torch.nonzero((cutoff > 0) & (cutoff < 1e-20)).flatten().tolist():
            others = (index == index[e]) & (torch.arange(len(index)) != e)
            if others.any():
                above.append((logits[e] - logits[others].max(dim=0).values.clamp_min(0.0)).max().item())
        return keep(logits, index, cutoff, n)

    direction = torch.tensor([-0.5, -0.4, 0.77], dtype=torch.float64)
    direction = direction / direction.norm()

    def energy(distance):
        return energy_forces(model, torch.cat([base, (distance * direction)[None]]), torch.tensor([14, 8, 8, 20]))[0]

    model_module._segment_cutoff_softmax = record
    try:
        jump = abs(energy(5.0 - 1e-13) - energy(5.0 + 1e-13))
    finally:
        model_module._segment_cutoff_softmax = keep
    if strength > 0.0:
        assert max(above) > 30.0, "the leaving bond must have the largest logit of an atom with other bonds, by far"
    assert jump < 1e-10


def test_a_null_channel_alone_gives_no_weight():
    index = torch.zeros(2, dtype=torch.long)
    alpha = _segment_cutoff_softmax(torch.full((2, 1), -1e4), index, torch.ones(2), 1)
    assert alpha.abs().max().item() == 0.0 and math.isfinite(alpha.sum().item())
