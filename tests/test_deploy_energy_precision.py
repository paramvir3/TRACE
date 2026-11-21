"""The exported total energy is accumulated in float64 (benchmark step 1, 2026-11-21).

The model runs in float32. Its per-atom energies carry a relative error of a few float32 epsilons each, but summing
N of them, plus per-species reference energies of hundreds to thousands of eV, in float32 adds an error of order
ulp(|E_total|) per addition: 0.03 eV at 3.3e5 eV (CsPbI3 10k), and it changes with the summation order (it moved by
0.04 eV at a LAMMPS neighbour rebuild with the atoms unmoved). The deployed energy model therefore sums in float64:
the total then carries only the per-atom float32 errors, bounded by a few eps32 * sum_i |E_i|, independent of N.
Forces and virial are unchanged (float32 derivatives of the same energy).
"""
import copy

import torch

from flashace.model import TransformersACE
from transformers_ace.deploy import LAMMPSAOTForceModel, LAMMPSEnergyModel

R_MAX = 4.0
EPS32 = torch.finfo(torch.float32).eps
SPECIES = (55, 82, 53)
# Per-species reference energies of CsPbI3 size, not representable in float32 (given in float64).
REFERENCE = {55: -1234.567891234, 82: -5432.109876543, 53: -987.654321987}


def _model():
    torch.manual_seed(0)
    model = TransformersACE(
        r_max=R_MAX, l_max=1, num_radial=4, hidden_dim=8, num_layers=1, correlation_channels=4,
    ).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _baseline():
    table = torch.zeros(max(SPECIES) + 1, dtype=torch.float64)
    for z, e in REFERENCE.items():
        table[z] = e
    return table


def _inputs(n_atoms=256, box=16.0):
    g = torch.Generator().manual_seed(1)
    pos = torch.rand(n_atoms, 3, generator=g, dtype=torch.float64) * box
    z = torch.tensor([SPECIES[i % 3] for i in range(n_atoms)])
    cell = torch.eye(3, dtype=torch.float64) * box
    d = pos[None, :, :] - pos[:, None, :]
    shift = -torch.round(d / box)
    r = torch.linalg.norm(d + shift * box, dim=-1)
    recv, send = torch.nonzero((r < R_MAX) & (r > 0), as_tuple=True)
    edge_index = torch.stack((send, recv))
    edge_shift = shift[recv, send]
    return z, pos, cell, edge_index, edge_shift, torch.zeros(6, dtype=torch.float64), torch.ones(n_atoms)


def _as(inputs, dtype):
    return tuple(t.to(dtype) if t.is_floating_point() else t for t in inputs)


def _reference_energy(model, inputs):
    """float64 model without reference energies, plus the exact float64 sum of the reference energies; and the
    per-atom energies (one-hot masks) for the error bound."""
    ml = LAMMPSEnergyModel(copy.deepcopy(model)).double().eval()
    x = _as(inputs, torch.float64)
    n = x[1].shape[0]
    per_atom = []
    for i in range(n):
        mask = torch.zeros(n, dtype=torch.float64)
        mask[i] = 1.0
        per_atom.append(float(ml(*x[:6], mask)))
    e_ml = float(ml(*x))
    e_ref = sum(REFERENCE[int(z)] for z in x[0])
    return e_ml + e_ref, e_ref, per_atom


def test_total_energy_carries_only_the_per_atom_float32_errors():
    model = _model()
    inputs = _inputs()
    expected, e_ref, per_atom = _reference_energy(model, inputs)
    deploy = LAMMPSEnergyModel(model, atomic_energy_tensor=_baseline()).eval()
    produced = float(deploy(*_as(inputs, torch.float32)))
    # each per-atom energy: a few eps32 relative error (64 is generous); the reference energies are exact in float64.
    bound = 64.0 * EPS32 * sum(abs(e) for e in per_atom)
    error = abs(produced - expected)
    assert error <= bound, f"|E - E_ref| = {error:.3e} eV > bound {bound:.3e} eV (total {expected:.6f} eV)"
    # the bound is far below one float32 ulp of the total: a float32 sum could not meet it in general
    assert bound < 0.25 * (abs(e_ref) * EPS32)


def test_reference_energies_are_kept_in_float64():
    deploy = LAMMPSEnergyModel(_model(), atomic_energy_tensor=_baseline())
    assert deploy.atomic_energy_tensor.dtype is torch.float64
    assert float(deploy.atomic_energy_tensor[82]) == REFERENCE[82]


def test_force_program_returns_float64_energy_and_float32_forces_and_virial():
    model = _model()
    program = LAMMPSAOTForceModel(LAMMPSEnergyModel(model, atomic_energy_tensor=_baseline()).eval()).eval()
    energy, forces, virial = program(*_as(_inputs(n_atoms=32, box=8.0), torch.float32))
    assert energy.dtype is torch.float64 and energy.ndim == 0
    assert forces.dtype is torch.float32 and virial.dtype is torch.float32
    assert torch.isfinite(forces).all() and torch.isfinite(virial).all()
