"""Tier 4.4b (2026-11-19): the generated, factorised Clebsch-Gordan kernel, on a CUDA GPU (skipped without one).

Pre-registered precision bar (written before the first GPU run; the same as Tier 4.4a's):
- IEEE mode equals the dense outer-product path (Tier 4.1) to float32 round-off: 1e-6 relative in the output,
  1e-5 in both gradients;
- 3xTF32 mode is accepted only if it matches IEEE mode within 1e-5 relative in the output and both gradients;
- the whole force program with generated kernels matches the program without to 1e-5 relative, and its exported
  AOTInductor package matches eager to 1e-5 relative.
"""

import sys
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _model():
    from test_cg_codegen_reference import _h100_like

    return _h100_like()


def _contraction(generated=True, tf32x3=False):
    from transformers_ace.aot import make_aot_compatible

    converted = make_aot_compatible(_model().float().cuda(), dense_node_maps=True, generated_cg=generated,
                                    tf32x3=tf32x3).eval()
    return converted.ace.contractions[0]


def _rel(x, y):
    return float((x - y).abs().max()) / float(y.abs().max())


def _run(tp, a, b, grad):
    out = tp(a, b)
    ga, gb = torch.autograd.grad((out * grad).sum(), (a, b))
    return out, ga, gb


def _operands(tp, n=5003):
    torch.manual_seed(4)
    return (torch.randn(n, tp.d1, device="cuda", requires_grad=True),
            torch.randn(n, tp.d2, device="cuda", requires_grad=True))


def test_ieee_generated_kernel_matches_the_dense_path():
    plain, gen = _contraction(generated=False), _contraction()
    a, b = _operands(plain)
    grad = torch.randn(a.shape[0], plain.table_t.shape[0], device="cuda")
    o1, a1, b1 = _run(plain, a, b, grad)
    o2, a2, b2 = _run(gen, a, b, grad)
    print("ieee vs dense (out, grad a, grad b):", _rel(o2, o1), _rel(a2, a1), _rel(b2, b1))
    assert _rel(o2, o1) <= 1e-6
    assert _rel(a2, a1) <= 1e-5 and _rel(b2, b1) <= 1e-5


def test_tf32x3_matches_ieee_within_the_preregistered_bar():
    ieee, tf = _contraction(), _contraction(tf32x3=True)
    a, b = _operands(ieee)
    grad = torch.randn(a.shape[0], ieee.table_t.shape[0], device="cuda")
    o1, a1, b1 = _run(ieee, a, b, grad)
    o2, a2, b2 = _run(tf, a, b, grad)
    errors = (_rel(o2, o1), _rel(a2, a1), _rel(b2, b1))
    print("tf32x3 vs ieee (out, grad a, grad b):", errors)
    assert max(errors) <= 1e-5


def test_generated_kernels_in_the_program_and_its_package(tmp_path):
    from test_aot_fused_edges import BASE, _inputs
    from transformers_ace.aot import compile_aot_force_program, load_aot_force_program, make_aot_compatible
    from transformers_ace.deploy import LAMMPSAOTForceModel, LAMMPSEnergyModel

    model = _model().float().cuda()
    inputs = tuple(t.float().cuda() if t.is_floating_point() else t.cuda() for t in _inputs())

    def program(**kw):
        return LAMMPSAOTForceModel(LAMMPSEnergyModel(make_aot_compatible(model, dense_node_maps=True, **BASE, **kw).eval(),
                                                     local_rows=6).cuda().eval())

    gen, plain = program(generated_cg=True), program()
    expected, produced = plain(*inputs), gen(*inputs)
    for name, p, e in zip(("energy", "forces", "virial"), produced, expected):
        assert float((p - e).abs().max()) <= 1e-5 * max(1.0, float(e.abs().max())), name
    package = compile_aot_force_program(gen, inputs, tmp_path / "gen.pt2")
    compiled = load_aot_force_program(package, device_index=0)(*inputs)
    for name, p, e in zip(("energy", "forces", "virial"), compiled, produced):
        assert float((p - e).abs().max()) <= 1e-5 * max(1.0, float(e.abs().max())), name
