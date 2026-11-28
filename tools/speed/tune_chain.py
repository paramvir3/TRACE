"""Time the generated node-chain kernels alone (option 1, step 2; 2026-11-20) at the H100 model's shapes: forward
and forward + backward against the separate generated CG kernels with three order-mix products. One launch setting per
process (TRACE_CHAIN_LAUNCH="bn,warps;bn,warps"), so a sweep is a shell loop.

    TRACE_CHAIN_LAUNCH="16,4;16,4" python tools/speed/tune_chain.py CHECKPOINT [n_rows]
"""
import os
import sys

import torch

from transformers_ace import TransformersACECalculator
from transformers_ace.aot import make_aot_compatible
from transformers_ace.chain_codegen import op_for_chain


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
    fused = make_aot_compatible(model, dense_node_maps=True, generated_cg=True, fused_node_chain=True,
                                generated_chain=True).cuda().eval()
    chain = fused.ace.node_chain
    op = op_for_chain(chain.chain_name, chain.chain_specs)
    torch.manual_seed(0)
    d = fused.ace.contractions[0].d1
    dens = torch.randn(n, d, device="cuda", requires_grad=True)
    g = torch.randn(n, chain.stacked.shape[1], device="cuda")

    def fwd_chain():
        return op(dens, chain.chain_wf, chain.chain_wa, chain.chain_wb, False) @ chain.stacked

    def fwd_sep():
        levels, c = [dens], dens
        for tp in fused.ace.contractions:
            c = tp(c, dens)
            levels.append(c)
        return sum(x @ m.dense for x, m in zip(levels, fused.ace.order_mix))

    for name, fn in (("chain", fwd_chain), ("separate", fwd_sep)):
        with torch.no_grad():
            f = timed(fn)
        fb = timed(lambda: torch.autograd.grad((fn() * g).sum(), dens))
        print(f"{os.environ.get('TRACE_CHAIN_LAUNCH', 'default'):>12s} {name:8s} fwd {f:6.3f} ms  fwd+bwd {fb:6.3f} ms",
              flush=True)


if __name__ == "__main__":
    main()
