"""T2 of the inference-speed work (2026-11-19): the per-species fold of the ACE density's radial weights.

The density's per-edge tensor-product weights are ``W(r) = L(h(r))``, with ``L`` the radial net's last layer (linear, no
bias) and ``h`` its hidden activations. They contract with the sender's embedding ``x(z_j)``, which takes one value per
species. So ``sum_u x_u(z) W_u(r)`` is ``h(r) @ B_z`` with one small matrix ``B_z`` per species, and the
``[E, weight_numel]`` weight tensor is never formed. The fold is exact; these tests pin that in float64 against the
unfolded program (padding included), that the radial net's last layer is no longer evaluated per edge, and that the
fold is only offered where it is exact.
"""

import pytest
import torch

from flashace.model import TransformersACE, TransformersACEV3
from transformers_ace.aot import make_aot_compatible, pad_lammps_inputs
from transformers_ace.deploy import LAMMPSAOTForceModel, LAMMPSEnergyModel

R_MAX = 4.0
SPECIES = (55, 82, 53)


def _model():
    torch.manual_seed(0)
    return TransformersACE(r_max=R_MAX, l_max=2, num_radial=4, hidden_dim=8, num_layers=1, correlation_order=3,
                           correlation_channels=8, attention_num_heads=2).double().eval()


def _program(model, species=None):
    converted = make_aot_compatible(model, species=species).double().eval()
    return LAMMPSAOTForceModel(LAMMPSEnergyModel(converted).double().eval()).eval()


def _inputs():
    torch.manual_seed(1)
    pos = torch.rand(8, 3, dtype=torch.float64) * 3.5
    pairs = [(s, r) for r in range(8) for s in range(8) if s != r and torch.linalg.norm(pos[s] - pos[r]) < R_MAX]
    raw = (torch.tensor([55, 82, 53, 53, 53, 55, 82, 53]), pos, torch.eye(3, dtype=torch.float64) * 20.0,
           torch.tensor(pairs, dtype=torch.long).T.contiguous(), torch.zeros((len(pairs), 3), dtype=torch.float64),
           torch.tensor([0.01, -0.02, 0.005, 0.003, -0.004, 0.002], dtype=torch.float64),
           torch.tensor([1, 1, 1, 1, 1, 1, 0, 0], dtype=torch.float64))     # the last two rows act as ghosts
    return pad_lammps_inputs(raw, 16, 96, R_MAX)


def test_species_fold_reproduces_the_unfolded_program():
    model, inputs = _model(), _inputs()
    expected = _program(model)(*inputs)
    produced = _program(model, species=SPECIES)(*inputs)
    for name, p, e in zip(("energy", "forces", "virial"), produced, expected):
        scale = float(e.abs().max())
        assert scale > 0, name
        assert float((p - e).abs().max()) <= 1e-12 * scale, name


def test_species_fold_does_not_form_the_per_edge_weight_tensor():
    program = _program(_model(), species=SPECIES)
    last = program.energy_model.ace.radial_net[-1]
    calls = []
    hook = last.register_forward_hook(lambda module, args, out: calls.append(tuple(out.shape)))
    program(*_inputs())
    hook.remove()
    assert calls == []


def test_without_species_the_conversion_is_unchanged():
    model = _model()
    plain = make_aot_compatible(model)
    assert not hasattr(plain.ace, "species_fold")


def test_species_fold_refuses_an_architecture_it_does_not_cover():
    torch.manual_seed(0)
    v3 = TransformersACEV3(r_max=R_MAX, l_max=1, num_radial=4, hidden_dim=8, num_layers=1).double().eval()
    with pytest.raises(ValueError, match="species fold"):
        make_aot_compatible(v3, species=SPECIES)


def test_species_fold_accepts_a_type_map_that_repeats_an_element():
    # Two LAMMPS types of one element need a repeated symbol in the package's type map (the pair style wants one
    # entry per LAMMPS type), so the export passes repeated atomic numbers. The fold is over distinct species.
    model, inputs = _model(), _inputs()
    expected = _program(model)(*inputs)
    produced = _program(model, species=(55, 82, 53, 53))(*inputs)
    for name, p, e in zip(("energy", "forces", "virial"), produced, expected):
        scale = float(e.abs().max())
        assert scale > 0, name
        assert float((p - e).abs().max()) <= 1e-12 * scale, name
