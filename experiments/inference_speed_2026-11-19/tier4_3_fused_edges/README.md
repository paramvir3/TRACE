# Tier 4.3: fused per-receiver edge kernels (started 2026-11-19)

## Why now (measured, Nsight on tcm-pc10, 4.1 + splines)

| workload | GPU ms/call | Triton (edge-side) | GEMM |
|---|---:|---:|---:|
| CsPbI3 10,240 | 8.51 | 4.82 (57 %) | 3.65 (43 %) |
| water 11,664 (92.8 edges/atom) | 27.59 | 20.29 (74 %) | 7.15 (26 %) |

Water's edge path costs ~18.7 ns per edge (fwd + bwd), i.e. ~8 kB of memory traffic per edge at 448 GB/s; a fused pass
needs a few hundred bytes (estimate). This is where the remaining gap to Symmetrix on water is.

## Feasibility spike (`tools/speed/spike_triton_op.py`, tcm-pc10, torch 2.11.0+cu128)

A toy edge scatter with a hand-written backward, two Triton kernels registered with `torch.library.triton_op` and
`register_autograd`:
- under `torch.func.grad_and_value` (the current force program, T1): FAILS, "In order to use an autograd.Function with
  functorch transforms ... it must override the setup_context staticmethod" (raised although setup_context is given);
- with `torch.autograd.grad` inside the traced function: PASSES. Both custom ops appear in the make_fx graph, survive
  AOTInductor packaging and the C++ AOTIModelPackageLoader, and match the pure-PyTorch reference: dE 32 on |E| 2.9e8
  (1.1e-7 relative), max dF 0.5 on max |F| 3.7e6 (1.4e-7 relative): float32 round-off with atomic adds.

Consequence: with fused kernels, `LAMMPSAOTForceModel` takes the gradient with `torch.autograd.grad` (still one forward).

## Design (to be built test-first)

Edges arrive grouped by receiver (LAMMPS i-major order), so per-receiver CSR offsets follow from one count.
- 4.3a density pass: per edge, spline lookup g_s(r), Y_l(r_hat), feature assembly, accumulate into the receiver's
  density in registers (no [E, 60] tensor); backward from grad_density per edge to grad of the edge vector, scattered
  to sender and receiver. Pure-PyTorch reference implementation for CPU tests on the Mac; Triton path tested against it
  on the GPU.
- 4.3b attention pass: per edge, spline keys and bias, logit with the folded query, online softmax with the null
  channel (exact, Milakov & Gimelshein), aggregation of alpha * f_e with f_e recomputed (not stored); backward from the
  per-receiver statistics.
- Pass criteria: package reproduces the unfused program to float32 round-off (export verification, energy/forces/
  virial); finite-difference force check; NVE drift unchanged; then the same LAMMPS head-to-head.

## 4.3a built and measured (same day)

Code: `transformers_ace/fused_edges.py` (plain-PyTorch reference of the fused weighted edge-feature sum and its
hand-written backward; `EdgeFusion`), `transformers_ace/fused_edges_triton.py` (Triton forward and backward, v2),
`make_aot_compatible(..., fuse_edges=True)` / `aot_deploy --fuse-edges` (needs `--spline-knots`; the force program
then differentiates with `torch.autograd.grad`, one forward). The density (weight 1) and the attention aggregation
(weights = alpha) both use it; the [E, F] edge-feature tensor is never formed.

Tests: `test_fused_edges_reference.py` (3, float64, CPU: harmonics and derivatives, fused sum vs unfused, hand
backward vs autograd; a mutation check of three injected backward errors caught all three), `test_aot_fused_edges.py`
(4, CPU), `test_fused_edges_gpu.py` (3, GPU: Triton vs reference, fused vs unfused program, exported package vs eager).

What went wrong on the way, and the cause found for each (measured, not guessed):
- v1 (one lane per output channel, 9-way harmonic selection): backward 3.5 ms per call at 10k atoms.
- v2 (block-wise, factored backward): fast alone (0.11-0.16 ms backward, 0.2-0.6 ms forward at 195k edges) and in
  eager (0.150 / 0.462 ms), but 2.7 / 1.07 ms inside the AOTInductor package: the package's compiled signature typed
  the Python float arguments (r_min, step, r_max, s0-s2) as fp64 (eager Triton: fp32), promoting the kernel to fp64,
  ~1/64 of the fp32 rate on this GPU. Fix: the six constants passed as one float32 tensor.
- Casting them with `.to(tl.float32)` instead broke Inductor's kernel analysis (Python floats there); an argument named
  `params` collides with Triton's launcher ("failed to specialize argument of type: dict"); renamed `consts`.

Model program (bench_aot.py, tcm-pc10; all with T1-T6, splines 1024, dense node maps):

| workload | without fusion | with 4.3a |
|---|---:|---:|
| CsPbI3 10,240 | 8.18 ms | 8.14 ms |
| CsPbI3 20,480 | 16.99 ms | 16.74 ms |
| water 11,664 (species H O) | 26.34 ms | 21.31 ms |

LAMMPS MD against Symmetrix (same GPU and LAMMPS; ms/step):

| system | TRACE 4.1 + splines | TRACE + 4.3a | Symmetrix float32 | Symmetrix float32-mixed |
|---|---:|---:|---:|---:|
| CsPbI3 10,240 (NVE) | 9.80 | 10.05 | 12.06 | 10.56 |
| CsPbI3 20,480 (NVE) | 19.98 | 20.28 | 23.55 | 21.18 |
| water 11,664 (frozen) | 32.14 | 26.33 | 33.57 | 28.59 |

The fusion pays where edges are dense (water, 92.8 per atom: 1.22x) and costs 1.5-2.5 % where they are sparse
(CsPbI3, 19.1 per atom). With the better configuration per system, TRACE (splines) is faster than Symmetrix
float32-mixed on all three cases (1.08x, 1.06x, 1.09x) and than Symmetrix float32 by 1.18-1.27x.

Invalid runs kept, not used: the first water benchmarks of 4.3a passed the CsPbI3 species list (55 82 53), so every
water atom fell into the null-species row (zero forces); moved to `invalid_water_species/` on tcm-pc10.
