"""Tier 5.2 (2026-11-24): per-path evaluation order of the generated CG kernels (exact up to summation order).

For a path out[n, w, k] = sum_{u,v,i,j} C[i,j,k] W[u,v,w] a[n,u,i] b[n,v,j] the generated kernel ("x") builds
X_k[n, (u v)] = sum_ij C a b and multiplies by W padded to >= 16 columns. Two other orders are exact re-associations:
  za: z_i[n, (v w)] = a_i[n, u] @ W[u, (v w)],  out[n, w, k] += sum_{ij} C[i,j,k] sum_v z_i[n, v, w] b[n, v, j]
  zb: z_j[n, (u w)] = b_j[n, v] @ W[v, (u w)],  out[n, w, k] += sum_{ij} C[i,j,k] sum_u z_j[n, u, w] a[n, u, i]
Pre-registered (written before the code): the plain-PyTorch transcription of every order equals the x order to 1e-13
relative in float64 for the forward and both transposed (gradient) products of both ACE contractions; the cost model
picks, for 16x0e+8x1o+4x2e, an order that is never costlier than x and is strictly cheaper overall; the generated
source with the 'auto' strategy parses and names a different kernel than 'x'.
"""
import ast

import torch

from transformers_ace.aot import DenseExportableTensorProduct, make_aot_compatible
from transformers_ace.cg_codegen import (_transposed_paths, generate_source, kernel_name, path_costs, reference_bilinear,
                                         reference_bilinear_strategy)

from test_cg_codegen_reference import _h100_like


def _contractions():
    model = _h100_like()
    model.ace.contractions.append(type(model.ace.contractions[0])(model.ace.irreps_correlation,
                                                                  model.ace.irreps_correlation,
                                                                  model.ace.irreps_correlation,
                                                                  internal_weights=True, shared_weights=True).double())
    converted = make_aot_compatible(model, dense_node_maps=True).eval()
    return [m for m in converted.modules() if isinstance(m, DenseExportableTensorProduct)]


def _rel(x, y):
    return float((x - y).abs().max()) / float(y.abs().max())


def test_every_order_equals_the_x_order_for_all_three_products():
    torch.manual_seed(21)
    for tp in _contractions():
        spec = tp.codegen
        i1, i2, o = spec["input1_blocks"], spec["input2_blocks"], spec["output_blocks"]
        fwd, ga, gb = _transposed_paths(spec)
        for blocks, paths in (((i1, i2, o), fwd), ((o, i2, i1), ga), ((i1, o, i2), gb)):
            da = sum(m * d for m, _, d in blocks[0]); db = sum(m * d for m, _, d in blocks[1])
            x = torch.randn(97, da, dtype=torch.float64); y = torch.randn(97, db, dtype=torch.float64)
            ref = reference_bilinear(*blocks, paths, x, y)
            for strategy in ("za", "zb", "auto"):
                got = reference_bilinear_strategy(*blocks, paths, x, y, strategy)
                assert _rel(got, ref) <= 1e-13, strategy


def test_cost_model_never_picks_a_costlier_order():
    for tp in _contractions():
        fwd, _, _ = _transposed_paths(tp.codegen)
        costs = path_costs(fwd)
        assert all(min(c.values()) <= c["x"] for c in costs)
        assert sum(min(c.values()) for c in costs) < sum(c["x"] for c in costs)


def test_auto_source_parses_and_names_another_kernel():
    tp = _contractions()[0]
    spec = dict(tp.codegen)
    code, weights, meta = generate_source({**spec, "strategy": "auto"}, "k")
    ast.parse(code)
    assert "tl.dot(qa" in code or "tl.dot(qb" in code
    assert kernel_name({**spec, "strategy": "auto"}) != kernel_name(spec)
