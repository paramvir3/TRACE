"""Tier 4.1 of the inference-speed work (2026-11-19): per-atom equivariant maps as dense matrix products for export.

- Each frozen ``o3.Linear`` (ExportableLinear) becomes one ``[N, D_in] @ [D_in, D_out]`` with the block-structured
  weight expanded at export (the extra entries are exact zeros).
- Each frozen shared-weight tensor product (ExportableFullyConnectedTensorProduct with internal weights; the ACE
  contractions) becomes ``(a outer b) @ T`` with the dense bilinear table ``T[D1 * D2, D3]`` built from its paths.
Exact up to summation order. The tests pin that in float64 against the per-block program, alone and with every other
export rewrite, and that the converted modules are the dense ones.
"""

import torch

from flashace.model import TransformersACE
from transformers_ace.aot import (
    DenseExportableLinear,
    DenseExportableTensorProduct,
    make_aot_compatible,
    pad_lammps_inputs,
)
from transformers_ace.deploy import LAMMPSAOTForceModel, LAMMPSEnergyModel

R_MAX = 4.0
SPECIES = (55, 82, 53)


def _model():
    torch.manual_seed(0)
    return TransformersACE(r_max=R_MAX, l_max=2, num_radial=4, hidden_dim=8, num_layers=2, correlation_order=4,
                           correlation_channels=8, attention_num_heads=2).double().eval()


def _program(model, local_rows=None, **kw):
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


def test_dense_node_maps_reproduce_the_per_block_program():
    model, inputs = _model(), _inputs()
    _assert_same(_program(model, dense_node_maps=True)(*inputs), _program(model)(*inputs))


def test_dense_node_maps_compose_with_every_other_rewrite():
    model, inputs = _model(), _inputs()
    full = dict(species=SPECIES, fold_attention=True, share_radial_basis=True)
    _assert_same(_program(model, local_rows=6, dense_node_maps=True, **full)(*inputs), _program(model)(*inputs))


def test_the_node_maps_are_the_dense_ones():
    converted = make_aot_compatible(_model(), dense_node_maps=True)
    ace = converted.ace
    assert all(isinstance(m, DenseExportableTensorProduct) for m in ace.contractions)
    assert all(isinstance(m, DenseExportableLinear) for m in ace.order_mix)
    for block in converted.layers:
        assert isinstance(block.out_proj, DenseExportableLinear)
        assert all(isinstance(m, DenseExportableLinear) for m in block.value_proj)
    assert not isinstance(ace.tp_density, DenseExportableTensorProduct)     # per-edge weights: not a shared map


def test_dense_tensor_product_multiplies_with_the_transposed_table():
    """cuBLAS picks a much slower kernel for the tall-thin [N, 3600] @ [3600, 60] above ~10k rows on the RTX 5060 Ti
    (measured 2026-11-19: 2.47 ms at 20,481 rows); the transposed problem (T^T outer^T)^T takes 1.42 ms. The module
    stores T^T and computes the product in that orientation."""
    converted = make_aot_compatible(_model(), dense_node_maps=True)
    tp = converted.ace.contractions[0]
    assert tuple(tp.table_t.shape) == (tp.table_t.shape[0], tp.d1 * tp.d2)
    first, second = torch.randn(5, tp.d1, dtype=torch.float64), torch.randn(5, tp.d2, dtype=torch.float64)
    outer = (first.unsqueeze(-1) * second.unsqueeze(-2)).reshape(5, -1)
    # Both sides are the same length-n dot products, summed in an order the BLAS kernel chooses. Each carries at most
    # gamma_n * (|outer| @ |T|) of rounding (Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., §3.1), so
    # their difference is bounded by twice that. A fixed rtol (formerly 1e-13, atol=0) is not: elements that cancel to
    # ~1e-3 against O(1) terms reached 7e-14 under a mere reordering, and the merge run on main failed on 2026-11-28.
    table = tp.table_t.t()
    n = outer.shape[1]
    eps = torch.finfo(torch.float64).eps
    gamma_n = n * eps / (1 - n * eps)
    bound = 2 * gamma_n * (outer.abs() @ table.abs())
    assert bool(((tp(first, second) - outer @ table).abs() <= bound).all())
