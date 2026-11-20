"""Tier 4.3a (2026-11-19): the fused edge-feature sums inside the exported program, on the CPU reference path.

``fuse_edges=True`` replaces the ACE density and the attention aggregation with ``EdgeFusion`` (weighted per-receiver
sums of the edge features, never forming the [E, F] tensor). On CUDA that is the Triton kernel (tests in
test_fused_edges_gpu.py); here, on the CPU, the plain-PyTorch reference, which must reproduce the spline program it
replaces in float64. The force program then differentiates with torch.autograd.grad and still runs the model once.
"""

import torch

from flashace.model import TransformersACE
from transformers_ace.aot import make_aot_compatible, pad_lammps_inputs
from transformers_ace.deploy import LAMMPSAOTForceModel, LAMMPSEnergyModel

R_MAX = 4.0
SPECIES = (55, 82, 53)
BASE = dict(species=SPECIES, fold_attention=True, share_radial_basis=True, spline_knots=256)


def _model():
    torch.manual_seed(0)
    return TransformersACE(r_max=R_MAX, l_max=2, num_radial=4, hidden_dim=8, num_layers=2, correlation_order=3,
                           correlation_channels=8, attention_num_heads=2).double().eval()


def _program(model, local_rows=6, **kw):
    converted = make_aot_compatible(model, **kw).double().eval()
    return LAMMPSAOTForceModel(LAMMPSEnergyModel(converted, local_rows=local_rows).double().eval()).eval()


def _inputs():
    torch.manual_seed(1)
    grid = torch.tensor([[i, j, k] for i in range(2) for j in range(2) for k in range(2)], dtype=torch.float64)
    pos = 1.0 + 1.6 * grid + 0.2 * (2 * torch.rand(8, 3, dtype=torch.float64) - 1)
    pairs = [(s, r) for r in range(6) for s in range(8) if s != r and torch.linalg.norm(pos[s] - pos[r]) < R_MAX]
    raw = (torch.tensor([55, 82, 53, 53, 53, 55, 82, 53]), pos, torch.eye(3, dtype=torch.float64) * 20.0,
           torch.tensor(pairs, dtype=torch.long).T.contiguous(), torch.zeros((len(pairs), 3), dtype=torch.float64),
           torch.tensor([0.01, -0.02, 0.005, 0.003, -0.004, 0.002], dtype=torch.float64),
           torch.tensor([1, 1, 1, 1, 1, 1, 0, 0], dtype=torch.float64))
    return pad_lammps_inputs(raw, 16, 96, R_MAX)


def _assert_same(produced, expected):
    for name, p, e in zip(("energy", "forces", "virial"), produced, expected):
        scale = float(e.abs().max())
        assert scale > 0, name
        assert float((p - e).abs().max()) <= 1e-12 * scale, name


def test_fused_edges_reproduce_the_spline_program():
    model, inputs = _model(), _inputs()
    _assert_same(_program(model, fuse_edges=True, **BASE)(*inputs), _program(model, **BASE)(*inputs))


def test_fused_edges_with_dense_node_maps():
    model, inputs = _model(), _inputs()
    _assert_same(_program(model, fuse_edges=True, dense_node_maps=True, **BASE)(*inputs), _program(model, **BASE)(*inputs))


def test_fused_program_runs_the_model_once_and_forms_no_edge_features():
    program = _program(_model(), fuse_edges=True, **BASE)
    calls, assembled = [], []
    hook = program.energy_model.register_forward_pre_hook(lambda m, a: calls.append(1))
    fold = program.energy_model.ace.species_fold
    original = fold.assemble
    fold.assemble = lambda *a, **k: assembled.append(1) or original(*a, **k)
    try:
        program(*_inputs())
    finally:
        fold.assemble = original
        hook.remove()
    assert calls == [1] and assembled == []


def test_fuse_edges_needs_splines():
    import pytest

    with pytest.raises(ValueError, match="fuse_edges"):
        make_aot_compatible(_model(), species=SPECIES, fold_attention=True, share_radial_basis=True, fuse_edges=True)
