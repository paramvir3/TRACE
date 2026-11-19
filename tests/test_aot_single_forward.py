"""T1 of the inference-speed work (2026-11-19): the AOT force program evaluates the energy model once.

The program returns the energy and its derivatives with respect to positions and strain. Computing the energy
separately and then calling ``torch.func.grad`` runs the whole model forward twice; ``torch.func.grad_and_value``
returns the same value and gradients from one forward. The tests pin both halves of that claim: one call of the
energy model, and outputs unchanged against the two-pass reference, in float64, on a tiny model.
"""

import torch

from flashace.model import TransformersACE
from transformers_ace.aot import make_aot_compatible, pad_lammps_inputs
from transformers_ace.deploy import LAMMPSAOTForceModel, LAMMPSEnergyModel

R_MAX = 4.0


def _program_and_inputs():
    torch.manual_seed(0)
    model = TransformersACE(r_max=R_MAX, l_max=1, num_radial=4, hidden_dim=8, num_layers=1, correlation_order=2,
                            correlation_channels=4, attention_num_heads=1).double().eval()
    energy = LAMMPSEnergyModel(make_aot_compatible(model).double().eval()).double().eval()
    program = LAMMPSAOTForceModel(energy).eval()
    torch.manual_seed(1)
    pos = torch.rand(6, 3, dtype=torch.float64) * 3.0
    pairs = [(s, r) for r in range(6) for s in range(6) if s != r and torch.linalg.norm(pos[s] - pos[r]) < R_MAX]
    raw = (torch.tensor([55, 82, 53, 53, 53, 55]), pos, torch.eye(3, dtype=torch.float64) * 20.0,
           torch.tensor(pairs, dtype=torch.long).T.contiguous(), torch.zeros((len(pairs), 3), dtype=torch.float64),
           torch.tensor([0.01, -0.02, 0.005, 0.003, -0.004, 0.002], dtype=torch.float64), torch.ones(6, dtype=torch.float64))
    return program, pad_lammps_inputs(raw, 16, 96, R_MAX)


def _two_pass_reference(program, inputs):
    z, pos, cell, edge_index, edge_shift, strain, mask = inputs

    def f(p, s):
        return program.energy_model(z, p, cell, edge_index, edge_shift, s, mask)

    energy = f(pos, strain)
    gp, gs = torch.func.grad(f, argnums=(0, 1))(pos, strain)
    virial = torch.stack((-gs[0], -gs[1], -gs[2], -0.5 * gs[3], -0.5 * gs[4], -0.5 * gs[5]))
    return energy, -gp, virial


def test_force_program_evaluates_the_energy_model_once():
    program, inputs = _program_and_inputs()
    calls = []
    hook = program.energy_model.register_forward_pre_hook(lambda module, args: calls.append(1))
    program(*inputs)
    hook.remove()
    assert len(calls) == 1


def test_one_pass_program_reproduces_the_two_pass_reference():
    program, inputs = _program_and_inputs()
    produced = program(*inputs)
    expected = _two_pass_reference(program, inputs)
    for name, p, e in zip(("energy", "forces", "virial"), produced, expected):
        scale = float(e.abs().max())
        assert scale > 0, name
        assert float((p - e).abs().max()) <= 1e-12 * scale, name
