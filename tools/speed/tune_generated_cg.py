"""Per-kernel tuning of the generated CG kernels (Tier 4.4b, 2026-11-19): forward, grad_a and grad_b timed alone
for block sizes and warp counts, with Triton's register and spill counts, IEEE and tf32x3.

    python tools/speed/tune_generated_cg.py CHECKPOINT [n_rows]
"""
import sys

import torch
import triton

from transformers_ace import TransformersACECalculator
from transformers_ace.aot import make_aot_compatible
from transformers_ace.cg_codegen import build, kernel_name


def timed(fn, reps=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(reps):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / reps


def main():
    model = TransformersACECalculator(model_path=sys.argv[1], device="cpu").model.float()
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 10241
    tp = make_aot_compatible(model, dense_node_maps=True).eval().ace.contractions[0]
    _, weights, meta = build(tp.codegen)
    module = sys.modules[kernel_name(tp.codegen)]
    torch.manual_seed(0)
    a, b, g = (torch.randn(n, 60, device="cuda") for _ in range(3))
    ws = [w.float().cuda() for w in weights]
    jobs = {"fwd": (a, b, ws[0], meta["d_o"]), "ga": (g, b, ws[1], meta["d_a"]), "gb": (a, g, ws[2], meta["d_b"])}
    for kname, (x, y, w, width) in jobs.items():
        kernel = getattr(module, f"{kernel_name(tp.codegen)}_{kname}")
        for prec in ("ieee", "tf32x3"):
            for bn in (16, 32):
                for warps in (2, 4, 8):
                    out = torch.empty(n, width, device="cuda")
                    try:
                        compiled = kernel[(triton.cdiv(n, bn),)](x, y, w, out, n, BN=bn, PREC=prec, num_warps=warps)
                        ms = timed(lambda: kernel[(triton.cdiv(n, bn),)](x, y, w, out, n, BN=bn, PREC=prec, num_warps=warps))
                        print(f"{kname:3s} {prec:6s} BN={bn:3d} warps={warps}  {ms:7.3f} ms  regs {compiled.n_regs:3d}  "
                              f"spills {compiled.n_spills}", flush=True)
                    except Exception as err:          # noqa: BLE001  (a config that does not compile)
                        print(f"{kname:3s} {prec:6s} BN={bn:3d} warps={warps}  failed: {type(err).__name__}", flush=True)


if __name__ == "__main__":
    main()
