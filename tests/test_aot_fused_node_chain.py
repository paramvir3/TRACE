"""Option 1 of the inference-speed work, step 1 (2026-11-20): the ACE node chain with one order-mix product.

output = center + sum_k X_k M_k  (X_0 = D, X_1 = C1 = CG1(D, D), X_2 = C2 = CG2(C1, D), ...) is evaluated as
center + [X_0 | X_1 | ...] [M_0; M_1; ...]: one matrix product instead of one per body order (exact up to summation
order). Pre-registered: energy, forces and virial equal the per-block program to 1e-12 relative in float64, alone and
with every other rewrite; the converted chain holds one stacked matrix.
"""

import torch

from test_aot_dense_node_maps import SPECIES, _assert_same, _inputs, _model, _program
from transformers_ace.aot import make_aot_compatible


def test_fused_node_chain_reproduces_the_per_block_program():
    model, inputs = _model(), _inputs()
    _assert_same(_program(model, dense_node_maps=True, fused_node_chain=True)(*inputs), _program(model)(*inputs))


def test_fused_node_chain_composes_with_every_other_rewrite():
    model, inputs = _model(), _inputs()
    full = dict(species=SPECIES, fold_attention=True, share_radial_basis=True)
    _assert_same(_program(model, local_rows=6, dense_node_maps=True, fused_node_chain=True, **full)(*inputs),
                 _program(model)(*inputs))


def test_fused_node_chain_holds_one_stacked_matrix():
    converted = make_aot_compatible(_model(), dense_node_maps=True, fused_node_chain=True)
    ace = converted.ace
    stacked = ace.node_chain.stacked
    assert tuple(stacked.shape) == (sum(m.dense.shape[0] for m in ace.order_mix), ace.order_mix[0].dense.shape[1])
