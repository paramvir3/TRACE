"""Time one ACE contraction alone (Tier 4.4b, 2026-11-19): dense outer-product path (4.1) vs the generated,
factorised kernel (IEEE and 3xTF32), forward and forward+backward, at the H100 model's shapes.

    python tools/speed/bench_generated_cg.py CHECKPOINT [n_rows ...]
"""
import sys

import torch

from transformers_ace import TransformersACECalculator
from transformers_ace.aot import make_aot_compatible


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
    rows = [int(x) for x in sys.argv[2:]] or [10241, 20481]
    variants = {"dense": {}, "gen_ieee": {"generated_cg": True}, "gen_tf32x3": {"generated_cg": True, "tf32x3": True}}
    tps = {k: make_aot_compatible(model, dense_node_maps=True, **kw).cuda().eval().ace.contractions[0]
           for k, kw in variants.items()}
    for n in rows:
        torch.manual_seed(0)
        a = torch.randn(n, 60, device="cuda", requires_grad=True)
        b = torch.randn(n, 60, device="cuda", requires_grad=True)
        g = torch.randn(n, 60, device="cuda")
        for name, tp in tps.items():
            with torch.no_grad():
                fwd = timed(lambda: tp(a, b))
            both = timed(lambda: torch.autograd.grad((tp(a, b) * g).sum(), (a, b)))
            print(f"n={n:6d} {name:11s} fwd {fwd:7.3f} ms  fwd+bwd {both:7.3f} ms", flush=True)


if __name__ == "__main__":
    main()
