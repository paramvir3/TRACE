"""Tier 5.7 (2026-11-24): the attention's value maps, output map and layer scale as one export-time matrix (exact).

In the folded attention forward (transformers_ace.aot._folded_attention_forward)
    update = out_proj( sum_h V_h(a_h) / heads ) * s
with V_h, out_proj linear and bias-free (DenseExportableLinear) and s the frozen per-component layer scale. So
    update = [a_0 | a_1 | ...] @ M,   M = [V_0; V_1; ...] @ W_out @ diag(s) / heads,
one [N, heads * D] @ [heads * D, D_out] product instead of `heads` products into D_out and one D_out x D_out product.
The product of equivariant maps is equivariant; only the float summation order changes.

Pre-registered (written before the code): energy, forces and virial equal the program without the merge to 1e-12
relative in float64, alone and with every other rewrite, with a non-uniform layer scale; the merged matrix has shape
[heads * D_in, D_out]; the option refuses to run without dense_node_maps and fold_attention.
"""

import pytest
import torch

from test_aot_dense_node_maps import SPECIES, _assert_same, _inputs, _model, _program
from transformers_ace.aot import make_aot_compatible

FULL = dict(species=SPECIES, fold_attention=True, share_radial_basis=True)


def _model_with_scale():
    model = _model()
    torch.manual_seed(7)
    with torch.no_grad():
        for block in model.layers:
            if block.layer_scale_attn is not None:
                block.layer_scale_attn.copy_(0.5 + torch.rand_like(block.layer_scale_attn))   # non-uniform
    return model


def test_merged_value_out_reproduces_the_program():
    model, inputs = _model_with_scale(), _inputs()
    _assert_same(_program(model, dense_node_maps=True, merged_value_out=True, **FULL)(*inputs),
                 _program(model, dense_node_maps=True, **FULL)(*inputs))


def test_merged_value_out_composes_with_every_other_rewrite():
    model, inputs = _model_with_scale(), _inputs()
    _assert_same(_program(model, local_rows=6, dense_node_maps=True, fused_node_chain=True, merged_value_out=True,
                          **FULL)(*inputs),
                 _program(model)(*inputs))


def test_merged_matrix_shape():
    converted = make_aot_compatible(_model_with_scale(), dense_node_maps=True, merged_value_out=True, **FULL)
    for block in converted.layers:
        heads = block.num_heads
        d_in = block.value_proj[0].dense.shape[0]
        d_out = block.out_proj.dense.shape[1]
        assert tuple(block.merged_value_out.shape) == (heads * d_in, d_out)


def test_merged_value_out_needs_its_prerequisites():
    with pytest.raises(ValueError, match="merged_value_out"):
        make_aot_compatible(_model(), merged_value_out=True, **FULL)
    with pytest.raises(ValueError, match="merged_value_out"):
        make_aot_compatible(_model(), dense_node_maps=True, merged_value_out=True)
