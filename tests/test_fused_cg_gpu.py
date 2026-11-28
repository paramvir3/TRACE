"""Tier 4.4a (2026-11-19): the fused Clebsch-Gordan Triton kernel, on a CUDA GPU (skipped without one).

Pre-registered precision bar (written before the first GPU run):
- IEEE mode equals the outer-product reference (DenseExportableTensorProduct on its PyTorch path) to float32
  round-off: 1e-6 relative in the output, 1e-5 in the gradients;
- 3xTF32 mode is accepted only if it matches IEEE mode within 1e-5 relative in the output and in both gradients.
Plus the whole program with fused node kernels against the program without, and its exported package against eager.
"""

import sys
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _contraction(tf32x3=False, fused=True):
    from test_aot_fused_edges import _model
    from transformers_ace.aot import make_aot_compatible

    converted = make_aot_compatible(_model().float().cuda(), dense_node_maps=True,
                                    fused_node_kernels=fused, tf32x3=tf32x3).eval()
    return converted.ace.contractions[0]


def _operands(tp, n=5000):
    torch.manual_seed(4)
    a = torch.randn(n, tp.d1, device="cuda", requires_grad=True)
    b = torch.randn(n, tp.d2, device="cuda", requires_grad=True)
    return a, b


def _reference(tp, a, b):
    outer = (a.unsqueeze(-1) * b.unsqueeze(-2)).reshape(a.shape[0], tp.d1 * tp.d2)
    return (tp.table_t @ outer.t()).t()


def _rel(x, y):
    return float((x - y).abs().max()) / float(y.abs().max())


def _run(tp, a, b, grad):
    out = tp(a, b)
    ga, gb = torch.autograd.grad((out * grad).sum(), (a, b))
    return out, ga, gb


def test_ieee_kernel_matches_the_outer_product_reference():
    tp = _contraction()
    a, b = _operands(tp)
    ref = _reference(tp, a, b)
    grad = torch.randn_like(ref)
    out, ga, gb = _run(tp, a, b, grad)
    ra, rb = torch.autograd.grad((ref * grad).sum(), (a, b))
    assert _rel(out, ref) <= 1e-6
    assert _rel(ga, ra) <= 1e-5 and _rel(gb, rb) <= 1e-5


def test_tf32x3_matches_ieee_within_the_preregistered_bar():
    a, b = _operands(_contraction())
    ieee, tf = _contraction(tf32x3=False), _contraction(tf32x3=True)
    grad = torch.randn(a.shape[0], ieee.d3, device="cuda")
    o1, a1, b1 = _run(ieee, a, b, grad)
    o2, a2, b2 = _run(tf, a, b, grad)
    errors = (_rel(o2, o1), _rel(a2, a1), _rel(b2, b1))
    print("tf32x3 vs ieee, relative max errors (out, grad a, grad b):", errors)
    assert max(errors) <= 1e-5


def test_fused_node_kernels_in_the_program_and_its_package(tmp_path):
    from test_aot_fused_edges import BASE, _inputs, _model
    from transformers_ace.aot import compile_aot_force_program, load_aot_force_program, make_aot_compatible
    from transformers_ace.deploy import LAMMPSAOTForceModel, LAMMPSEnergyModel

    model = _model().float().cuda()
    inputs = tuple(t.float().cuda() if t.is_floating_point() else t.cuda() for t in _inputs())

    def program(**kw):
        return LAMMPSAOTForceModel(LAMMPSEnergyModel(make_aot_compatible(model, dense_node_maps=True, **BASE, **kw).eval(),
                                                     local_rows=6).cuda().eval())

    fused, plain = program(fused_node_kernels=True), program()
    expected, produced = plain(*inputs), fused(*inputs)
    for name, p, e in zip(("energy", "forces", "virial"), produced, expected):
        assert float((p - e).abs().max()) <= 1e-5 * max(1.0, float(e.abs().max())), name
    package = compile_aot_force_program(fused, inputs, tmp_path / "cg.pt2")
    compiled = load_aot_force_program(package, device_index=0)(*inputs)
    for name, p, e in zip(("energy", "forces", "virial"), compiled, produced):
        assert float((p - e).abs().max()) <= 1e-5 * max(1.0, float(e.abs().max())), name
