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


def _trainable_model(perturb: bool):
    # radial_trainable=True: the descriptor's and every attention block's radial basis carry their own Parameters.
    # Training moves them apart; perturb=True stands in for that.
    torch.manual_seed(0)
    model = TransformersACE(r_max=R_MAX, l_max=2, num_radial=4, hidden_dim=8, num_layers=2, correlation_order=3,
                            correlation_channels=8, attention_num_heads=2, radial_trainable=True).double().eval()
    blocks = [b for b in model.layers if getattr(b, "radial_bias", None) is not None]
    assert blocks and any(True for b in blocks for _ in b.radial_basis.parameters())    # the case under test occurs
    if perturb:
        with torch.no_grad():
            for p in blocks[0].radial_basis.parameters():
                p.mul_(1.05)
    return model


def test_auto_shares_the_radial_basis_only_where_it_is_the_same():
    import pytest

    inputs = _inputs()
    for perturb in (False, True):
        model = _trainable_model(perturb)
        _assert_same(_program(model, species=SPECIES, fold_attention=True, share_radial_basis="auto")(*inputs),
                     _program(model)(*inputs))
    with pytest.raises(ValueError, match="radial basis differs"):
        make_aot_compatible(_trainable_model(True), species=SPECIES, fold_attention=True, share_radial_basis=True)


def test_the_deploy_default_shares_the_radial_basis_only_where_exact():
    from transformers_ace.aot_deploy import default_rewrites

    options = default_rewrites(("Cs", "Pb", "I", "I"), architecture_version=2)
    assert options == dict(species=[55, 82, 53, 53], fold_attention=True, share_radial_basis="auto")
    assert default_rewrites(("H", "O"), architecture_version=3) == dict(species=None, fold_attention=True,
                                                                          share_radial_basis=False)


def test_auto_does_share_an_identical_radial_basis():
    # The default model's attention bases equal the descriptor's: "auto" must share them (no per-block evaluation).
    program = _program(_model(), species=SPECIES, fold_attention=True, share_radial_basis="auto")
    blocks = [b for b in program.energy_model.layers if getattr(b, "radial_bias", None) is not None]
    assert blocks
    calls = []
    hooks = [b.radial_basis.register_forward_hook(lambda m, a, o: calls.append(1)) for b in blocks]
    program(*_inputs())
    for h in hooks:
        h.remove()
    assert calls == []
