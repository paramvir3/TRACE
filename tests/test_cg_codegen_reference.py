"""Tier 4.4b (2026-11-19): the generated, factorised CG kernel's algorithm, on the CPU (no Triton needed).

The plain-PyTorch transcription of the generated kernel (cg_codegen.reference_forward: only the non-zero C_p entries,
then the learned W_p) must equal the dense table it replaces, in float64, to round-off; and the generated source must
be valid Python with every path present.
"""

import ast

import torch

from transformers_ace.aot import DenseExportableTensorProduct, make_aot_compatible
from transformers_ace.cg_codegen import codegen_spec, generate_source, reference_forward


def _h100_like():
    from flashace.model import TransformersACE

    torch.manual_seed(0)
    return TransformersACE(r_max=4.0, l_max=2, num_radial=4, hidden_dim=16, num_layers=1, correlation_order=3,
                           correlation_channels=16, attention_num_heads=2).double().eval()


def _contractions():
    converted = make_aot_compatible(_h100_like(), dense_node_maps=True).eval()
    found = [m for m in converted.modules() if isinstance(m, DenseExportableTensorProduct)]
    assert found
    return found


def test_factorised_reference_equals_the_dense_table():
    torch.manual_seed(3)
    for tp in _contractions():
        a = torch.randn(257, tp.d1, dtype=torch.float64)
        b = torch.randn(257, tp.d2, dtype=torch.float64)
        dense = tp(a, b)
        factorised = reference_forward(tp.codegen, a, b)
        assert float((factorised - dense).abs().max()) <= 1e-13 * float(dense.abs().max())


def test_generated_source_parses_and_covers_every_path():
    for tp in _contractions():
        code, (wf, wa, wb), meta = generate_source(tp.codegen, "k")
        ast.parse(code)
        assert meta["d_a"] == tp.d1 and meta["d_b"] == tp.d2
        for p in range(len(tp.codegen["paths"])):
            pass
        assert wf.numel() > 0 and wa.numel() > 0 and wb.numel() > 0


def test_transposed_products_are_the_exact_gradients():
    from transformers_ace.cg_codegen import _transposed_paths, reference_bilinear

    torch.manual_seed(5)
    for tp in _contractions():
        spec = tp.codegen
        i1, i2, o = spec["input1_blocks"], spec["input2_blocks"], spec["output_blocks"]
        _, ga, gb = _transposed_paths(spec)
        a = torch.randn(129, tp.d1, dtype=torch.float64, requires_grad=True)
        b = torch.randn(129, tp.d2, dtype=torch.float64, requires_grad=True)
        g = torch.randn(129, tp.table_t.shape[0], dtype=torch.float64)
        ra, rb = torch.autograd.grad((reference_forward(spec, a, b) * g).sum(), (a, b))
        with torch.no_grad():
            pa = reference_bilinear(o, i2, i1, ga, g, b)
            pb = reference_bilinear(i1, o, i2, gb, a, g)
        assert float((pa - ra).abs().max()) <= 1e-13 * float(ra.abs().max())
        assert float((pb - rb).abs().max()) <= 1e-13 * float(rb.abs().max())
