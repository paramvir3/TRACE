"""G-2 diagnosis: both float32 cutoff softmaxes (current torch, fused kernels) against the formula in float64."""
import sys

import torch

sys.path.insert(0, "tests")
from test_fused_softmax_gpu import _case  # noqa: E402

from flashace.model import _segment_cutoff_softmax  # noqa: E402
from transformers_ace.fused_softmax import fused_cutoff_softmax  # noqa: E402


def ref64(l, recv, c, n):
    """The reference formula in float64 (without its .float() cast)."""
    idx = recv[:, None].expand(-1, l.shape[1])
    m = torch.zeros((n, l.shape[1]), dtype=l.dtype, device=l.device).scatter_reduce(0, idx, l, reduce="amax",
                                                                                     include_self=True)
    num = c[:, None] * torch.exp(l - m[recv])
    den = torch.exp(-m).scatter_add(0, idx, num)
    return num / den[recv].clamp_min(1e-12)


def grads(fn, logits, cut, recv, n, w, dtype):
    l = logits.to(dtype).clone().requires_grad_(True)
    c = cut.to(dtype).clone().requires_grad_(True)
    a = fn(l, recv, c, n)
    g = torch.autograd.grad((a * w.to(dtype)).sum(), (l, c))
    return a.double(), g[0].double(), g[1].double()


for offset in (0.0, 100.0):
    for shuffle in (False, True):
        logits, recv, cut, n = _case(offset=offset, shuffle=shuffle)
        w = torch.randn(logits.shape, device="cuda", generator=torch.Generator("cuda").manual_seed(3))
        t = grads(ref64, logits, cut, recv, n, w, torch.float64)
        r = grads(_segment_cutoff_softmax, logits, cut, recv, n, w, torch.float32)
        f = grads(fused_cutoff_softmax, logits, cut, recv, n, w, torch.float32)
        out = []
        for k, name in ((0, "alpha"), (1, "dl"), (2, "dc")):
            scale = t[k].abs().max()
            floor = 1e-6 * scale
            er = float((r[k] - t[k]).abs().max() / scale)
            ef = float((f[k] - t[k]).abs().max() / scale)
            qr = float(((r[k] - t[k]).abs() / (t[k].abs() + floor)).flatten().sort().values[-max(1, t[k].numel() // 1000)])
            qf = float(((f[k] - t[k]).abs() / (t[k].abs() + floor)).flatten().sort().values[-max(1, t[k].numel() // 1000)])
            out.append(f"{name}: maxerr/max ref {er:.1e} fused {ef:.1e}; 99.9% elem-rel ref {qr:.1e} fused {qf:.1e}")
        print(f"offset {offset:5.1f} shuffle {int(shuffle)} | " + " | ".join(out), flush=True)
