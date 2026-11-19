"""T3 of the inference-speed work (2026-11-19): exact rewrites of the strict-local attention block for export.

1. Values after aggregation. Each head's value map is linear without bias, so
   ``sum_j alpha_jh V_h(f_j) = V_h(sum_j alpha_jh f_j)``: the value projection runs once per atom, not per edge.
2. Key fold. ``q_i . (W_k e_j) = (W_k^T q_i) . e_j``: the key projection is folded into the query per atom, and each
   edge only dots a ``num_heads x edge_scalar_dim`` vector with its normalised edge scalars.
The tests pin exactness in float64 against the unfolded program, alone and together with the species fold (T2), and
that the value and key projections no longer run per edge.
"""

import torch

from flashace.model import TransformersACE
from transformers_ace.aot import make_aot_compatible, pad_lammps_inputs
from transformers_ace.deploy import LAMMPSAOTForceModel, LAMMPSEnergyModel

R_MAX = 4.0
SPECIES = (55, 82, 53)


def _model(num_layers=2):
    torch.manual_seed(0)
    return TransformersACE(r_max=R_MAX, l_max=2, num_radial=4, hidden_dim=8, num_layers=num_layers,
                           correlation_order=3, correlation_channels=8, attention_num_heads=2).double().eval()


def _program(model, **kw):
    converted = make_aot_compatible(model, **kw).double().eval()
    return LAMMPSAOTForceModel(LAMMPSEnergyModel(converted).double().eval()).eval()


def _inputs():
    torch.manual_seed(1)
    pos = torch.rand(8, 3, dtype=torch.float64) * 3.5
    pairs = [(s, r) for r in range(8) for s in range(8) if s != r and torch.linalg.norm(pos[s] - pos[r]) < R_MAX]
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


def test_attention_fold_reproduces_the_unfolded_program():
    model, inputs = _model(), _inputs()
    _assert_same(_program(model, fold_attention=True)(*inputs), _program(model)(*inputs))


def test_attention_fold_composes_with_the_species_fold():
    model, inputs = _model(), _inputs()
    _assert_same(_program(model, species=SPECIES, fold_attention=True)(*inputs), _program(model)(*inputs))


def test_value_and_key_projections_no_longer_run_per_edge():
    program = _program(_model(), fold_attention=True)
    inputs = _inputs()
    n_rows, n_edges = int(inputs[0].shape[0]), int(inputs[3].shape[1])
    rows = []
    hooks = []
    for block in program.energy_model.layers:
        for value in block.value_proj:
            hooks.append(value.register_forward_hook(lambda m, a, o: rows.append(("value", int(a[0].shape[0])))))
        hooks.append(block.k_proj.register_forward_hook(lambda m, a, o: rows.append(("key", int(a[0].shape[0])))))
    program(*inputs)
    for h in hooks:
        h.remove()
    assert rows and all(kind == "value" and n == n_rows for kind, n in rows), (rows, n_rows, n_edges)
