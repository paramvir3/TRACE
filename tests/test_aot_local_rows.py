"""T5 and T6 of the inference-speed work (2026-11-19).

T5, one radial basis: every attention block of the v2 model evaluates the same frozen Bessel basis on the same edge
lengths as the ACE descriptor. With ``share_radial_basis`` the export evaluates it once.

T6, node work on local rows only: LAMMPS hands the program local atoms first, then ghosts and padding. Ghost and
padding rows receive no edges and their energies are masked, so their node work is unused. With ``local_rows = K``
the program runs the node work on rows ``0..K`` only; row ``K`` is a sink that takes every edge whose receiver lies at
or beyond ``K`` (only the padding edges, when ``nlocal <= K``), so the result is exact for any padding values. The
pair style must refuse ``nlocal > K``; the last test pins that it does.
"""

import re
from pathlib import Path

import pytest
import torch

from flashace.model import TransformersACE
from transformers_ace.aot import make_aot_compatible, pad_lammps_inputs
from transformers_ace.deploy import LAMMPSAOTForceModel, LAMMPSEnergyModel

R_MAX = 4.0
SPECIES = (55, 82, 53)
PAIR_STYLE = Path(__file__).resolve().parent.parent / "lammps" / "pair_style" / "pair_transformers_ace_aot.cpp"


def _model():
    torch.manual_seed(0)
    return TransformersACE(r_max=R_MAX, l_max=2, num_radial=4, hidden_dim=8, num_layers=2, correlation_order=3,
                           correlation_channels=8, attention_num_heads=2).double().eval()


def _program(model, local_rows=None, **kw):
    converted = make_aot_compatible(model, **kw).double().eval()
    return LAMMPSAOTForceModel(LAMMPSEnergyModel(converted, local_rows=local_rows).double().eval()).eval()


def _inputs():
    """Six local atoms, then two ghost rows (mask 0), then padding up to 16 rows."""
    torch.manual_seed(1)
    pos = torch.rand(8, 3, dtype=torch.float64) * 3.5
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


def test_shared_radial_basis_reproduces_the_program_and_runs_once():
    model, inputs = _model(), _inputs()
    program = _program(model, species=SPECIES, fold_attention=True, share_radial_basis=True)
    calls = []
    hooks = [block.radial_basis.register_forward_hook(lambda m, a, o: calls.append(1))
             for block in program.energy_model.layers]
    produced = program(*inputs)
    for h in hooks:
        h.remove()
    assert calls == []
    _assert_same(produced, _program(model)(*inputs))


@pytest.mark.parametrize("local_rows", [6, 9])
def test_local_rows_reproduce_the_full_program(local_rows):
    model, inputs = _model(), _inputs()
    expected = _program(model)(*inputs)
    _assert_same(_program(model, local_rows=local_rows)(*inputs), expected)
    _assert_same(_program(model, local_rows=local_rows, species=SPECIES, fold_attention=True,
                          share_radial_basis=True)(*inputs), expected)


def test_local_rows_limit_the_node_work():
    program = _program(_model(), local_rows=6)
    rows = []
    hook = program.energy_model.readout.register_forward_hook(lambda m, a, o: rows.append(int(a[0].shape[0])))
    program(*_inputs())
    hook.remove()
    assert rows == [7]          # 6 local rows and the sink


def test_local_rows_need_the_v2_descriptor():
    from flashace.model import TransformersACEV3

    torch.manual_seed(0)
    v3 = TransformersACEV3(r_max=R_MAX, l_max=1, num_radial=4, hidden_dim=8, num_layers=1).double().eval()
    with pytest.raises(ValueError, match="local_rows"):
        LAMMPSEnergyModel(make_aot_compatible(v3), local_rows=4)


def test_pair_style_refuses_more_local_atoms_than_the_local_capacity():
    source = PAIR_STYLE.read_text()
    assert re.search(r'metadata\.count\("max_local"\)', source)
    assert re.search(r"nlocal\s*>\s*max_local_", source)
