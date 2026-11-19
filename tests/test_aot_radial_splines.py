"""Tier 3 of the inference-speed work (2026-11-19): per-species cubic splines of the per-edge radial functions.

With T2, T3 and T5 every per-edge quantity of the v2 model is a function of the sender's species and the distance only:
the folded ACE radial weights g_z(r), each attention block's normalised edge keys LN(e0_z(r)) and its radial bias
b(r). ``spline_knots = K`` tabulates them once per species as cubic Hermite splines on [r_min, r_max] (values and
derivatives from the model itself, float64) and evaluates them per edge instead of the radial networks. This is an
approximation, so the tests check it against the exact program with tolerances fixed in advance (README of this step),
that the spline program's forces are the derivative of its own energy (conservative dynamics), that the radial networks
no longer run per edge, and that the option needs the exact rewrites it builds on.
"""

import pytest
import torch

from flashace.model import TransformersACE
from transformers_ace.aot import make_aot_compatible, pad_lammps_inputs
from transformers_ace.deploy import LAMMPSAOTForceModel, LAMMPSEnergyModel

R_MAX = 4.0
SPECIES = (55, 82, 53)
FULL = dict(species=SPECIES, fold_attention=True, share_radial_basis=True)


def _model():
    torch.manual_seed(0)
    return TransformersACE(r_max=R_MAX, l_max=2, num_radial=4, hidden_dim=8, num_layers=2, correlation_order=3,
                           correlation_channels=8, attention_num_heads=2).double().eval()


def _program(model, local_rows=6, **kw):
    converted = make_aot_compatible(model, **kw).double().eval()
    return LAMMPSAOTForceModel(LAMMPSEnergyModel(converted, local_rows=local_rows).double().eval()).eval()


def _inputs():
    # A perturbed grid (spacing 1.6 A, jitter +-0.2 A): every pair lies inside the tabulated range [0.5 A, r_max]
    # or beyond r_max. Random positions put two pairs at 0.47 A, below r_min, where the spline extrapolates.
    torch.manual_seed(1)
    grid = torch.tensor([[i, j, k] for i in range(2) for j in range(2) for k in range(2)], dtype=torch.float64)
    pos = 1.0 + 1.6 * grid + 0.2 * (2 * torch.rand(8, 3, dtype=torch.float64) - 1)
    pairs = [(s, r) for r in range(6) for s in range(8) if s != r and torch.linalg.norm(pos[s] - pos[r]) < R_MAX]
    raw = (torch.tensor([55, 82, 53, 53, 53, 55, 82, 53]), pos, torch.eye(3, dtype=torch.float64) * 20.0,
           torch.tensor(pairs, dtype=torch.long).T.contiguous(), torch.zeros((len(pairs), 3), dtype=torch.float64),
           torch.tensor([0.01, -0.02, 0.005, 0.003, -0.004, 0.002], dtype=torch.float64),
           torch.tensor([1, 1, 1, 1, 1, 1, 0, 0], dtype=torch.float64))
    return pad_lammps_inputs(raw, 16, 96, R_MAX)


def test_splines_match_the_exact_program():
    model, inputs = _model(), _inputs()
    n_local = 6
    e0, f0, v0 = _program(model, **FULL)(*inputs)
    e1, f1, v1 = _program(model, spline_knots=1024, **FULL)(*inputs)
    assert abs(float(e1 - e0)) <= 1e-6 * n_local
    assert float((f1 - f0).abs().max()) <= 1e-4
    assert float((v1 - v0).abs().max()) <= 1e-6 * float(v0.abs().max())


def _fd_error(program, h):
    z, pos, cell, edges, shift, strain, mask = _inputs()
    forces = program(z, pos, cell, edges, shift, strain, mask)[1]
    worst = 0.0
    for atom, axis in ((0, 0), (2, 1), (4, 2)):
        plus, minus = pos.clone(), pos.clone()
        plus[atom, axis] += h
        minus[atom, axis] -= h
        ep = program(z, plus, cell, edges, shift, strain, mask)[0]
        em = program(z, minus, cell, edges, shift, strain, mask)[0]
        worst = max(worst, abs(float(-(ep - em) / (2 * h)) - float(forces[atom, axis])))
    return worst


def test_spline_forces_are_the_derivative_of_the_spline_energy():
    """The step h = 1e-4 A minimises the finite-difference error of the exact program itself (measured 2026-11-19:
    3.8e-6 at 1e-6, 5.2e-8 at 1e-4, 3.3e-7 at 1e-3; the float32 softmax inside the model sets the round-off floor).
    The spline program must meet the same bound as the exact one."""
    model = _model()
    exact = _fd_error(_program(model, **FULL), 1e-4)
    spline = _fd_error(_program(model, spline_knots=256, **FULL), 1e-4)
    assert exact <= 2e-7
    assert spline <= 2e-7


def test_radial_networks_do_not_run_per_edge_with_splines():
    program = _program(_model(), spline_knots=256, **FULL)
    ace = program.energy_model.ace
    calls = []
    hooks = [ace.species_fold.hidden.register_forward_hook(lambda m, a, o: calls.append("hidden"))]
    for block in program.energy_model.layers:
        hooks.append(block.radial_bias.register_forward_hook(lambda m, a, o: calls.append("bias")))
        hooks.append(block.edge_scalar_norm.register_forward_hook(lambda m, a, o: calls.append("key norm")))
    program(*_inputs())
    for h in hooks:
        h.remove()
    assert calls == []


def test_splines_need_the_exact_rewrites():
    with pytest.raises(ValueError, match="spline_knots"):
        make_aot_compatible(_model(), species=SPECIES, spline_knots=256)


def test_inputs_stay_inside_the_tabulated_range():
    z, pos, cell, edges, *_ = _inputs()
    real = edges[:, edges[0] != edges[1]]
    lengths = (pos[real[0]] - pos[real[1]]).norm(dim=1)
    assert float(lengths[lengths < R_MAX].min()) >= 0.5
