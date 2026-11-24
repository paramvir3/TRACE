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


def test_symmetric_self_product_kernel_matches_the_generated_kernel():
    """Tier 5.1 (2026-11-24), pre-registered: the merged kernel on B(A, A) equals the unmerged generated kernel to
    float32 round-off (1e-6 relative output, 1e-5 gradient), and the whole force program and its package match."""
    from transformers_ace.aot import make_aot_compatible

    def first(sym):
        return make_aot_compatible(_model().float().cuda(), dense_node_maps=True, generated_cg=True,
                                   symmetric_cg=sym).eval().ace.contractions[0]

    plain, sym = first(False), first(True)
    assert sym.self_product and not plain.self_product
    torch.manual_seed(7)
    a = torch.randn(5003, plain.d1, device="cuda", requires_grad=True)
    grad = torch.randn(a.shape[0], plain.table_t.shape[0], device="cuda")
    o1 = plain(a, a)
    (g1,) = torch.autograd.grad((o1 * grad).sum(), (a,))
    o2 = sym(a, a)
    (g2,) = torch.autograd.grad((o2 * grad).sum(), (a,))
    print("symmetric vs generated (out, grad):", _rel(o2, o1), _rel(g2, g1))
    assert _rel(o2, o1) <= 1e-6 and _rel(g2, g1) <= 1e-5


def test_symmetric_cg_in_the_program_and_its_package(tmp_path):
    from test_aot_fused_edges import BASE, _inputs
    from transformers_ace.aot import compile_aot_force_program, load_aot_force_program, make_aot_compatible
    from transformers_ace.deploy import LAMMPSAOTForceModel, LAMMPSEnergyModel

    model = _model().float().cuda()
    inputs = tuple(t.float().cuda() if t.is_floating_point() else t.cuda() for t in _inputs())

    def program(**kw):
        return LAMMPSAOTForceModel(LAMMPSEnergyModel(make_aot_compatible(model, dense_node_maps=True, generated_cg=True,
                                                                         **BASE, **kw).eval(),
                                                     local_rows=6).cuda().eval())

    sym, plain = program(symmetric_cg=True, fused_node_chain=True), program(fused_node_chain=True)
    expected, produced = plain(*inputs), sym(*inputs)
    for name, p, e in zip(("energy", "forces", "virial"), produced, expected):
        assert float((p - e).abs().max()) <= 1e-5 * max(1.0, float(e.abs().max())), name
    package = compile_aot_force_program(sym, inputs, tmp_path / "sym.pt2")
    compiled = load_aot_force_program(package, device_index=0)(*inputs)
    for name, p, e in zip(("energy", "forces", "virial"), compiled, produced):
        assert float((p - e).abs().max()) <= 1e-5 * max(1.0, float(e.abs().max())), name


@pytest.mark.parametrize("symmetric", [False, True])
def test_auto_strategy_kernels_match_the_dense_path(symmetric):
    """Tier 5.2 (2026-11-24), pre-registered: the 'auto' order kernels (forward, grad_a, grad_b) against the dense
    path, same bars as 4.4b (1e-6 relative output, 1e-5 gradients); for the self-product with equal inputs."""
    from transformers_ace.aot import make_aot_compatible

    def first(**kw):
        return make_aot_compatible(_model().float().cuda(), dense_node_maps=True, **kw).eval().ace.contractions[0]

    plain = first()
    auto = first(generated_cg=True, cg_strategy="auto", symmetric_cg=symmetric)
    assert auto.codegen.get("strategy") == "auto"
    torch.manual_seed(9)
    a = torch.randn(5003, plain.d1, device="cuda", requires_grad=True)
    b = a if symmetric else torch.randn(5003, plain.d2, device="cuda", requires_grad=True)
    grad = torch.randn(a.shape[0], plain.table_t.shape[0], device="cuda")
    inputs = (a,) if symmetric else (a, b)
    o1 = plain(a, b)
    g1 = torch.autograd.grad((o1 * grad).sum(), inputs)
    o2 = auto(a, b)
    g2 = torch.autograd.grad((o2 * grad).sum(), inputs)
    print("auto vs dense (out, grads):", _rel(o2, o1), [_rel(x, y) for x, y in zip(g2, g1)])
    assert _rel(o2, o1) <= 1e-6
    assert all(_rel(x, y) <= 1e-5 for x, y in zip(g2, g1))


def test_auto_strategy_in_the_program_and_its_package(tmp_path):
    from test_aot_fused_edges import BASE, _inputs
    from transformers_ace.aot import compile_aot_force_program, load_aot_force_program, make_aot_compatible
    from transformers_ace.deploy import LAMMPSAOTForceModel, LAMMPSEnergyModel

    model = _model().float().cuda()
    inputs = tuple(t.float().cuda() if t.is_floating_point() else t.cuda() for t in _inputs())

    def program(**kw):
        return LAMMPSAOTForceModel(LAMMPSEnergyModel(make_aot_compatible(model, dense_node_maps=True, generated_cg=True,
                                                                         **BASE, **kw).eval(),
                                                     local_rows=6).cuda().eval())

    auto, plain = program(cg_strategy="auto", fused_node_chain=True), program(fused_node_chain=True)
    expected, produced = plain(*inputs), auto(*inputs)
    for name, p, e in zip(("energy", "forces", "virial"), produced, expected):
        assert float((p - e).abs().max()) <= 1e-5 * max(1.0, float(e.abs().max())), name
    package = compile_aot_force_program(auto, inputs, tmp_path / "auto.pt2")
    compiled = load_aot_force_program(package, device_index=0)(*inputs)
    for name, p, e in zip(("energy", "forces", "virial"), compiled, produced):
        assert float((p - e).abs().max()) <= 1e-5 * max(1.0, float(e.abs().max())), name
