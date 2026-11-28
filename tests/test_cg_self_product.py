"""Tier 5.1 (2026-11-24): the first ACE contraction is a self-product B(A, A); merge its mirror paths (exact).

For a shared-weight CG product with identical inputs, the path (l1, l2 -> l3) and its mirror (l2, l1 -> l3) build the
same outer products up to the exchange of the two factors, so
    sum_{u,v,i,j} C_q[j,i,k] W_q[v,u,w] A_vj A_ui = sum_{u,v,i,j} (r C_p[i,j,k]) W_q[v,u,w] A_ui A_vj
with C_q permuted = r C_p. One path with W_p + r W_q^T replaces the two. Pre-registered bars (written before the code):
- merged == original on equal inputs, float64, to 1e-13 relative (output and gradient);
- the merged spec has one path per unordered pair of input blocks (11 -> 8 for 16x0e+8x1o+4x2e);
- merging refuses products whose two inputs have different blocks;
- the converted module refuses a self-product call with two different tensors.
"""

import pytest
import torch

from transformers_ace.aot import DenseExportableTensorProduct, make_aot_compatible
from transformers_ace.cg_codegen import _transposed_paths, merge_self_product, reference_bilinear, reference_forward

from test_cg_codegen_reference import _h100_like


def _first_contraction():
    converted = make_aot_compatible(_h100_like(), dense_node_maps=True).eval()
    tp = converted.ace.contractions[0]
    assert isinstance(tp, DenseExportableTensorProduct)
    return tp


def _rel(x, y):
    return float((x - y).abs().max()) / float(y.abs().max())


def test_merged_self_product_equals_the_original_on_equal_inputs():
    tp = _first_contraction()
    merged = merge_self_product(tp.codegen)
    torch.manual_seed(11)
    a = torch.randn(301, tp.d1, dtype=torch.float64)
    assert _rel(reference_forward(merged, a, a), reference_forward(tp.codegen, a, a)) <= 1e-13
    assert _rel(reference_forward(merged, a, a), tp(a, a)) <= 1e-13


def test_merged_self_product_differs_on_unequal_inputs():
    """Sanity: the identity needs equal inputs; on different inputs the merged form is a different function."""
    tp = _first_contraction()
    merged = merge_self_product(tp.codegen)
    torch.manual_seed(12)
    a, b = torch.randn(64, tp.d1, dtype=torch.float64), torch.randn(64, tp.d2, dtype=torch.float64)
    assert _rel(reference_forward(merged, a, b), reference_forward(tp.codegen, a, b)) > 1e-3


def test_merged_spec_keeps_one_path_per_unordered_block_pair():
    tp = _first_contraction()
    spec, merged = tp.codegen, merge_self_product(tp.codegen)
    assert len(spec["paths"]) == 11 and len(merged["paths"]) == 8
    assert all(s["i1"] <= s["i2"] for s in merged["paths"])
    assert merged["input1_blocks"] == merged["input2_blocks"] == spec["input1_blocks"]


def test_merged_gradient_is_the_sum_of_the_two_transposed_products():
    """d/dA of B(A, A) with the merged spec equals the original's, and equals grad_a + grad_b of the merged
    bilinear (what autograd sums when the generated op is called as op(A, A))."""
    tp = _first_contraction()
    spec, merged = tp.codegen, merge_self_product(tp.codegen)
    torch.manual_seed(13)
    a = torch.randn(129, tp.d1, dtype=torch.float64, requires_grad=True)
    g = torch.randn(129, tp.table_t.shape[0], dtype=torch.float64)
    (ref,) = torch.autograd.grad((reference_forward(spec, a, a) * g).sum(), (a,))
    (mer,) = torch.autograd.grad((reference_forward(merged, a, a) * g).sum(), (a,))
    assert _rel(mer, ref) <= 1e-13
    i1, i2, o = merged["input1_blocks"], merged["input2_blocks"], merged["output_blocks"]
    _, ga, gb = _transposed_paths(merged)
    with torch.no_grad():
        both = reference_bilinear(o, i2, i1, ga, g, a) + reference_bilinear(i1, o, i2, gb, a, g)
    assert _rel(both, ref) <= 1e-13


def test_merge_refuses_different_input_blocks():
    tp = _first_contraction()
    spec = dict(tp.codegen)
    spec["input2_blocks"] = tuple(spec["input2_blocks"])[:-1]
    with pytest.raises(ValueError, match="same blocks"):
        merge_self_product(spec)


def test_self_product_module_refuses_two_different_tensors():
    tp = _first_contraction()
    tp.mark_self_product()
    torch.manual_seed(14)
    a, b = torch.randn(8, tp.d1, dtype=torch.float64), torch.randn(8, tp.d2, dtype=torch.float64)
    assert _rel(tp(a, a), _first_contraction()(a, a)) <= 1e-13
    with pytest.raises(ValueError, match="self-product"):
        tp(a, b)


def test_only_the_first_contraction_is_marked():
    converted = make_aot_compatible(_h100_like(), dense_node_maps=True, symmetric_cg=True).eval()
    flags = [getattr(m, "self_product", False) for m in converted.ace.contractions]
    assert flags[0] is True and not any(flags[1:])


def test_merged_spec_generates_valid_kernel_source():
    import ast

    from transformers_ace.cg_codegen import generate_source, kernel_name

    tp = _first_contraction()
    merged = merge_self_product(tp.codegen)
    code, (wf, wa, wb), meta = generate_source(merged, "k")
    ast.parse(code)
    assert meta["d_a"] == meta["d_b"] == tp.d1
    assert kernel_name(merged) != kernel_name(tp.codegen)
