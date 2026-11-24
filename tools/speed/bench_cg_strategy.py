"""Tier 5.2 (2026-11-24): time the generated CG kernels with the 'x' order (Tier 4.4b) against 'auto' (cheapest of
x / za / zb per path), for both ACE contractions of a checkpoint: forward alone, and forward + backward (grad_a and
grad_b kernels). Median of 5 x 50 launches. The first contraction is timed both plain and as the merged self-product
(5.1), called with equal inputs.

Pre-registered decision (before the first run): adopt 'auto' only if the second contraction's forward + backward is
at least 20% faster than 'x' at 10241 rows.

    python tools/speed/bench_cg_strategy.py CHECKPOINT [n_rows ...]
    python tools/speed/bench_cg_strategy.py --kernels CHECKPOINT [n_rows ...]   (per-kernel, interleaved; the protocol
                                                                                  the decision is taken on)
"""
import statistics
import sys

import torch

from transformers_ace import TransformersACECalculator
from transformers_ace.aot import make_aot_compatible


def timed(fn, reps=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(5):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(reps):
            fn()
        e.record()
        torch.cuda.synchronize()
        out.append(s.elapsed_time(e) / reps)
    return statistics.median(out)


def kernels(tp, x, y, g):
    """The generated forward op and its backward op (grad_a, grad_b), called directly."""
    from transformers_ace.cg_codegen import op_for

    op = op_for(tp.codegen)
    bwd = getattr(torch.ops.trace_aot, tp.codegen["_name"] + "_backward")
    w = (tp.cg_wf, tp.cg_wa, tp.cg_wb)
    return (lambda: op(x, y, *w, False)), (lambda: bwd(x, y, w[1], w[2], g, False))


def interleaved(cases, rounds=7, reps=100):
    """Every case once per round, after a long warm-up; median over rounds (rule 4: the first protocol gave identical
    kernels 3x apart, 2026-11-24)."""
    for fn in cases.values():
        for _ in range(50):
            fn()
    torch.cuda.synchronize()
    res = {k: [] for k in cases}
    for _ in range(rounds):
        for k, fn in cases.items():
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            s.record()
            for _ in range(reps):
                fn()
            e.record()
            torch.cuda.synchronize()
            res[k].append(s.elapsed_time(e) / reps)
    return {k: (statistics.median(v), min(v), max(v)) for k, v in res.items()}


def main_kernels():
    """Per-kernel interleaved protocol (forward op and backward op separately)."""
    import subprocess

    model = TransformersACECalculator(model_path=sys.argv[2], device="cpu").model.float()
    rows = [int(x) for x in sys.argv[3:]] or [10241, 20481]
    conv = {(st, sym): make_aot_compatible(model, dense_node_maps=True, generated_cg=True, cg_strategy=st,
                                           symmetric_cg=sym).cuda().eval().ace
            for st in ("x", "auto") for sym in (False, True)}
    clock = lambda: subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,temperature.gpu,power.draw",
                                    "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    for n in rows:
        torch.manual_seed(0)
        a = torch.randn(n, 60, device="cuda").contiguous()
        b = torch.randn(n, 60, device="cuda").contiguous()
        g = torch.randn(n, 60, device="cuda").contiguous()
        cases = {}
        for st in ("x", "auto"):
            for label, idx, sym, (x, y) in (("c1", 1, False, (a, b)), ("c0", 0, False, (a, b)), ("c0sym", 0, True, (a, a))):
                f, bk = kernels(conv[(st, sym)].contractions[idx], x, y, g)
                cases[(label, st, "fwd")] = f
                cases[(label, st, "bwd")] = bk
        print(f"n={n}: clock before {clock()}", flush=True)
        res = interleaved(cases)
        print(f"n={n}: clock after  {clock()}", flush=True)
        for label in ("c1", "c0", "c0sym"):
            line = []
            tot = {}
            for st in ("x", "auto"):
                fm, bm = res[(label, st, "fwd")][0], res[(label, st, "bwd")][0]
                tot[st] = fm + bm
                line.append(f"{st}: fwd {fm:.4f} [{res[(label, st, 'fwd')][1]:.4f}-{res[(label, st, 'fwd')][2]:.4f}] "
                            f"bwd {bm:.4f} [{res[(label, st, 'bwd')][1]:.4f}-{res[(label, st, 'bwd')][2]:.4f}]")
            print(f"n={n:6d} {label:6s} " + " | ".join(line) + f" | fwd+bwd auto/x {tot['auto'] / tot['x']:.3f}", flush=True)


def main():
    if sys.argv[1] == "--kernels":
        return main_kernels()
    model = TransformersACECalculator(model_path=sys.argv[1], device="cpu").model.float()
    rows = [int(x) for x in sys.argv[2:]] or [10241, 20481]
    conv = {}
    for strategy in ("x", "auto"):
        for sym in (False, True):
            conv[(strategy, sym)] = make_aot_compatible(model, dense_node_maps=True, generated_cg=True,
                                                        cg_strategy=strategy, symmetric_cg=sym).cuda().eval().ace
    for n in rows:
        torch.manual_seed(0)
        a = torch.randn(n, 60, device="cuda", requires_grad=True)
        b = torch.randn(n, 60, device="cuda", requires_grad=True)
        g = torch.randn(n, 60, device="cuda")
        cases = [("contraction 1 B(C, A)", 1, False, (a, b)), ("contraction 0 B(A, B)", 0, False, (a, b)),
                 ("contraction 0 merged B(A, A)", 0, True, (a, a))]
        for label, idx, sym, (x, y) in cases:
            res = {}
            for strategy in ("x", "auto"):
                tp = conv[(strategy, sym)].contractions[idx]
                inputs = (x,) if x is y else (x, y)
                with torch.no_grad():
                    f = timed(lambda: tp(x, y))
                both = timed(lambda: torch.autograd.grad((tp(x, y) * g).sum(), inputs))
                res[strategy] = (f, both)
            fx, bx = res["x"]
            fa, ba = res["auto"]
            print(f"n={n:6d} {label:30s} x: fwd {fx:.3f} fwd+bwd {bx:.3f} ms | auto: fwd {fa:.3f} fwd+bwd {ba:.3f} ms"
                  f" | fwd+bwd ratio auto/x {ba / bx:.3f}", flush=True)


if __name__ == "__main__":
    main()
