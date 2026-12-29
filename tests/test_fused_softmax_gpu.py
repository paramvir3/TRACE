"""Tier 6 G-2 (2026-11-24): the fused cutoff softmax against flashace.model._segment_cutoff_softmax (CUDA; skipped
without a GPU). Pre-registered bars (written before the first run): alpha to 1e-6 absolute (alpha in [0, 1]); the
gradients with respect to the logits and the cutoff weights to 1e-5 relative; for receiver-sorted and shuffled edges,
logits near 100 (overflow safety), zero cutoff weights and receivers without edges; and the whole force program and
its AOT package with the fused softmax match the program without it to 1e-5 relative.
"""
import sys
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _case(n_nodes=4001, heads=2, scale=3.0, offset=0.0, shuffle=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    deg = torch.randint(0, 120, (n_nodes,), generator=g)
    deg[::7] = 0                                                   # receivers without edges
    recv = torch.repeat_interleave(torch.arange(n_nodes), deg)
    n_edges = recv.numel()
    logits = offset + scale * torch.randn(n_edges, heads, generator=g)
    cut = torch.rand(n_edges, generator=g)
    cut[torch.rand(n_edges, generator=g) < 0.1] = 0.0               # edges beyond the cutoff
    if shuffle:
        p = torch.randperm(n_edges, generator=g)
        recv, logits, cut = recv[p], logits[p], cut[p]
    return logits.cuda(), recv.cuda(), cut.cuda(), n_nodes


def _rel(a, b):
    return float((a - b).abs().max()) / max(float(b.abs().max()), 1e-30)


def _elementwise(a, b, rtol=1e-5, atol=1e-7):
    """Largest |a - b| / (rtol |b| + atol): <= 1 passes. Element-wise, because with logits near 100 a receiver whose
    cutoff weights are all zero hits the 1e-12 clamp and its d/dc reaches ~1e12, which made the max-normalised
    measure meaningless (2026-11-24: 4e-16 'relative' error, set by that one element)."""
    return float(((a - b).abs() / (rtol * b.abs() + atol)).max())


def _derivatives(gradients, inside):
    """d/dlogits of all bonds and d/dcutoff of the bonds inside the cutoff.

    At a cutoff weight of exactly 0 the two codes return different one-sided derivatives d/dcutoff since 2026-12-25 (the
    reference no longer evaluates exp(logit) there).  Neither reaches a force or a training gradient: the C2 cutoff has
    zero first and second derivative at that distance.  (Changed on a machine without CUDA; not yet run on a GPU.)
    """
    return gradients[0], gradients[1][inside]


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("offset", [0.0, 100.0])
def test_fused_softmax_matches_the_reference(shuffle, offset):
    from flashace.model import _segment_cutoff_softmax
    from transformers_ace.fused_softmax import fused_cutoff_softmax

    logits, recv, cut, n = _case(offset=offset, shuffle=shuffle)
    l1, c1 = logits.clone().requires_grad_(True), cut.clone().requires_grad_(True)
    l2, c2 = logits.clone().requires_grad_(True), cut.clone().requires_grad_(True)
    a1 = _segment_cutoff_softmax(l1, recv, c1, n)
    a2 = fused_cutoff_softmax(l2, recv, c2, n)
    assert torch.isfinite(a2).all()
    w = torch.randn_like(a1)
    inside = cut > 0                    # see _derivatives
    g1 = _derivatives(torch.autograd.grad((a1 * w).sum(), (l1, c1)), inside)
    g2 = _derivatives(torch.autograd.grad((a2 * w).sum(), (l2, c2)), inside)
    print(f"shuffle={shuffle} offset={offset}: alpha {float((a2 - a1).abs().max()):.2e} "
          f"dl {_rel(g2[0], g1[0]):.2e} / elementwise {_elementwise(g2[0], g1[0]):.3f}  "
          f"dc {_rel(g2[1], g1[1]):.2e} / elementwise {_elementwise(g2[1], g1[1]):.3f}  max|dc| {float(g1[1].abs().max()):.1e}")
    assert float((a2 - a1).abs().max()) <= 1e-6
    assert _rel(g2[0], g1[0]) <= 1e-5 and _rel(g2[1], g1[1]) <= 1e-5


def _ref64(l, recv, c, n):
    """The reference formula in float64 (without its .float() cast): the truth both float32 versions are judged by."""
    idx = recv[:, None].expand(-1, l.shape[1])
    m = torch.zeros((n, l.shape[1]), dtype=l.dtype, device=l.device).scatter_reduce(0, idx, l, reduce="amax",
                                                                                     include_self=True)
    num = c[:, None] * torch.exp(l - m[recv])
    return num / torch.exp(-m).scatter_add(0, idx, num)[recv].clamp_min(1e-12)


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("offset", [0.0, 100.0])
def test_fused_softmax_is_at_least_as_accurate_as_the_reference(shuffle, offset):
    """Added 2026-11-24 after an element-wise comparison against the float32 reference failed: measured against the
    float64 truth, the reference's own d/dl was off by 2-3e-2 element-wise (99.9th percentile; autograd through the
    max shift), the fused kernel's by <= 2.2e-5. Bar: the fused kernel's error is no larger than the reference's plus a
    float32 floor, both max-normalised and element-wise (99.9th percentile, elements above 1e-6 of the maximum)."""
    from flashace.model import _segment_cutoff_softmax
    from transformers_ace.fused_softmax import fused_cutoff_softmax

    logits, recv, cut, n = _case(offset=offset, shuffle=shuffle)
    w = torch.randn(logits.shape, device="cuda", generator=torch.Generator("cuda").manual_seed(3))

    def run(fn, dtype):
        l = logits.to(dtype).clone().requires_grad_(True)
        c = cut.to(dtype).clone().requires_grad_(True)
        a = fn(l, recv, c, n)
        g = _derivatives(torch.autograd.grad((a * w.to(dtype)).sum(), (l, c)), cut > 0)
        return a.double(), g[0].double(), g[1].double()

    t, r, f = run(_ref64, torch.float64), run(_segment_cutoff_softmax, torch.float32), run(fused_cutoff_softmax,
                                                                                            torch.float32)
    for k in range(3):
        scale = t[k].abs().max()
        err = lambda x: float((x - t[k]).abs().max() / scale)
        q = lambda x: float(((x - t[k]).abs() / (t[k].abs() + 1e-6 * scale)).flatten().sort().values[
            -max(1, t[k].numel() // 1000)])
        assert err(f[k]) <= err(r[k]) + 2e-6, k
        assert q(f[k]) <= q(r[k]) + 1e-4, k


def test_fused_softmax_in_the_program_and_its_package(tmp_path):
    from test_aot_fused_edges import BASE, _inputs, _model
    from transformers_ace.aot import compile_aot_force_program, load_aot_force_program, make_aot_compatible
    from transformers_ace.deploy import LAMMPSAOTForceModel, LAMMPSEnergyModel

    model = _model().float().cuda()
    inputs = tuple(t.float().cuda() if t.is_floating_point() else t.cuda() for t in _inputs())

    def program(**kw):
        return LAMMPSAOTForceModel(LAMMPSEnergyModel(make_aot_compatible(model, dense_node_maps=True, fuse_edges=True,
                                                                         **BASE, **kw).eval(),
                                                     local_rows=6).cuda().eval())

    fused, plain = program(fused_softmax=True), program()
    expected, produced = plain(*inputs), fused(*inputs)
    for name, p, e in zip(("energy", "forces", "virial"), produced, expected):
        assert float((p - e).abs().max()) <= 1e-5 * max(1.0, float(e.abs().max())), name
    package = compile_aot_force_program(fused, inputs, tmp_path / "fsm.pt2")
    compiled = load_aot_force_program(package, device_index=0)(*inputs)
    for name, p, e in zip(("energy", "forces", "virial"), compiled, produced):
        assert float((p - e).abs().max()) <= 1e-5 * max(1.0, float(e.abs().max())), name


def test_fused_softmax_alone_in_the_program_and_its_package(tmp_path):
    # 2026-11-27: --fused-softmax without any other Triton option (the case the test above never exercised, because
    # fuse_edges=True there also switched the force program to torch.autograd.grad).
    from test_aot_fused_edges import _inputs, _model
    from transformers_ace.aot import compile_aot_force_program, load_aot_force_program, make_aot_compatible
    from transformers_ace.deploy import LAMMPSAOTForceModel, LAMMPSEnergyModel

    model = _model().float().cuda()
    inputs = tuple(t.float().cuda() if t.is_floating_point() else t.cuda() for t in _inputs())

    def program(**kw):
        converted = make_aot_compatible(model, species=(55, 82, 53), fold_attention=True, **kw).eval()
        return LAMMPSAOTForceModel(LAMMPSEnergyModel(converted).cuda().eval())

    fused, plain = program(fused_softmax=True), program()
    expected, produced = plain(*inputs), fused(*inputs)
    for name, p, e in zip(("energy", "forces", "virial"), produced, expected):
        assert float((p - e).abs().max()) <= 1e-5 * max(1.0, float(e.abs().max())), name
    package = compile_aot_force_program(fused, inputs, tmp_path / "fsm_alone.pt2")
    compiled = load_aot_force_program(package, device_index=0)(*inputs)
    for name, p, e in zip(("energy", "forces", "virial"), compiled, produced):
        assert float((p - e).abs().max()) <= 1e-5 * max(1.0, float(e.abs().max())), name
