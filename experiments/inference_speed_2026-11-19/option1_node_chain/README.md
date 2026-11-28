# Option 1 — the fused per-atom ACE chain (2026-11-20, pc38, GPU otherwise idle)

The node chain of `ACEV2Descriptor._node_output`: `center + D M_0 + C1 M_1 + C2 M_2` with `C1 = CG_0(D, D)`,
`C2 = CG_1(C1, D)` (D: the density, 60 per atom; M_k: 60 -> 240). All timings: model call with LAMMPS padding
(`tools/speed/bench_cudagraph.py`), CsPbI3 10,240 atoms (18,432 / 217,088) and water 11,664 (28,672 / 1,114,112).

## Step 1 — one stacked order-mix product (kept; `--fused-node-chain`)

`FusedNodeChain`: `center + [D | C1 | C2] [M_0; M_1; M_2]`, one product forward and one backward instead of three each
and two full-width additions. Exact up to summation order: `tests/test_aot_fused_node_chain.py` (written red first),
1e-12 relative in float64 alone and with every other rewrite. `logs/chain1.log`: CsPbI3 3.800 / 3.791 -> 3.715 /
3.714 ms, water 9.532 / 9.520 -> 9.520 / 9.470 ms.

## Step 2 — the whole chain as one generated kernel (measured loss; opt-in `generated_chain=True`)

`transformers_ace/chain_codegen.py`: forward writes `X = [D | C1 | C2]` in one kernel; backward accumulates
`G_k += CG_k^a(G_{k+1}, D)`, `gD += CG_k^b(X_k, G_{k+1})` from the last level down (block barriers between levels).
Correct: float64 algebra (`tests/test_chain_codegen_reference.py`, 1e-13, two chained contractions) and on the GPU
(`tests/test_fused_node_chain_gpu.py`: X 4.6e-7, dL/dD 4.6e-7 relative against the dense contractions; program and
package within 1e-5). Kernel sweep (`logs/tune_chain.log`): forward 0.383 vs 0.430 ms for the separate kernels, forward +
backward 1.430 vs 1.33-1.80 ms (noisy). End to end (`logs/chain2.log`, 3 interleaved runs): 3.868 / 3.863 / 3.861 ms
against 3.724 / 3.743 / 3.719 ms for step 1. The chain is bound by the Clebsch-Gordan arithmetic, not by launches or
memory traffic, so fusing it does not pay; the barriers and longer code cost more.

## CG launch re-sweep with compensated TF32 (`logs/tune_tf32.log`)

IEEE at (16 rows, 4 warps): forward 0.142, grad_a 0.144, grad_b 0.142 ms; tf32x3's best 0.138-0.141 ms (no gain; IEEE
stays). grad_b had been at (16, 2), 0.191 ms; now (16, 4) like the others.

## Result (`logs/gb.log`, 3 interleaved runs each)

| ms per model call | before (d413) | step 1 | **step 1 + grad_b launch** |
|---|---:|---:|---:|
| CsPbI3 10,240 | 3.788 / 3.788 / 3.790 | 3.715 / 3.724 / 3.717 | **3.586 / 3.585 / 3.578** |
| water 11,664 | 9.531 / 9.531 / 9.519 | 9.474 / 9.476 / 9.474 | **9.327 / 9.326 / 9.327** |

Against d413: energy equal, forces 3.6e-7, virial 8.5e-9 relative.
