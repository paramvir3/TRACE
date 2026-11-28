# Option 2 — fused attention logits (2026-11-20, pc38, GPU otherwise idle)

## What changed (`--fused-attention`; needs `--fuse-edges`)

`transformers_ace/fused_attention.py`: per edge e (receiver i) and head h,
`l[e, h] = (sum_d q~[i, h, d] s_d(r_e) + b_h(r_e) - sigma_h r_e) / T` in one edge-parallel kernel that reads the
attention key and bias channels straight from the radial spline table (same arithmetic as RadialSplineTable) and writes
only l [E, H]. Before (tier 4.10), the 18 spline values per edge were written ([E, 18], 78 MB on water) and read back by
Inductor's logits kernel; its backward wrote a 16-wide key gradient. The cutoff softmax and the fused weighted edge sum
are unchanged. Hand-written backward: recomputes the splines and slopes; dL/dvec = dL/dr u; dL/dq~ by atomics, with
block-end sums for dense neighbourhoods (>= 32 edges per row; exact for any edge order). The density pass no longer
builds the attention spline cache on CUDA.

## Tests (`tests/test_fused_attention_gpu.py`, 6 pass on pc38)

Program with fused attention against the 4.10 path, local rows and not: forces <= 2.1e-7, virial <= 2.6e-7 relative;
H100 shapes; exported package against eager; the op and its gradients against autograd through the plain PyTorch logits
with per-edge atomics and with block-end sums (1e-5 / 1e-4).

## Model call (LAMMPS padding; `logs/att.log`, `logs/att2.log`; 3 interleaved runs)

| ms | option 1 (c3) | fused logits | + block-end backward |
|---|---:|---:|---:|
| CsPbI3 10,240 | 3.607 / 3.580 / 3.581 | 3.480 / 3.484 / 3.485 | 3.533 / 3.485 / 3.484 |
| water 11,664 | 9.314 / 9.317 / 9.333 | 8.973 / 8.970 / 8.967 | **8.906 / 8.852 / 8.868** |

Against option 1: energy equal, forces 2.8e-7 / 5.9e-7, virial 2.4e-9 / 7.5e-8 relative.

## LAMMPS MD (`logs/md415.log`; 4 threads; medians of 3 interleaved runs; ms per step = Loop time / 100)

| system | d413 (tiers 4.12-4.13) | **d415 (option 1 + 2)** | Symmetrix float32 (pc38) | float32-mixed (pc38) | vs float32 | vs mixed |
|---|---:|---:|---:|---:|---:|---:|
| CsPbI3 10,240 (2 fs) | 4.85 | **4.50** (38.4 ns/day) | 12.14 | 10.65 | 2.70x | 2.37x |
| CsPbI3 20,480 (2 fs) | 9.98 | **8.95** (19.3 ns/day) | 23.64 | 21.33 | 2.64x | 2.38x |
| water 11,664 (1 fs) | 11.12 | **10.30** (8.4 ns/day) | 33.77 | 28.73 | 3.28x | 2.79x |

(Symmetrix: `../tier4_12_sink_filter/logs/final38.log`, same machine and inputs.) Thermo output d413 vs d415: equal to
the printed precision except last-digit float32 round-off. Outlier runs (TRACE only, 1 in 3: d413 10k 9.23, 20k 12.21,
water 13.42; d415 20k 9.66, water 12.03 ms) are excluded by the median; not yet explained (host-side jitter suspected).

## Profile after option 2 (`logs/prof_a_*.csv`)

Water, 9.26 ms device time: fused edge forward 2.41, edge backward 1.54, logits backward 0.69 (before the block-end
sums), node GEMMs ~0.85, CG 1.04, logits forward 0.43. CsPbI3 10k, 3.53 ms: edge forward 0.64, CG 0.88, node GEMMs
0.73, edge backward 0.30, logits 0.20.

## The slow runs: thread oversubscription (`logs/jitter.log`)

24 consecutive CsPbI3 10k runs with d415 and the steady-state section profiler, 8 each at OMP_NUM_THREADS = 4, 3, 2
(pc38 has 4 cores; GPU idle). At 4 threads 3 of 8 runs were slow (8.7, 7.6, 5.4 ms per step): in them the device edge
filter took 1.1-3.0 ms per step instead of 0.25 and the model call 4.3-4.7 ms instead of 3.64, i.e. the OpenMP threads
competed with LAMMPS's main thread and the CUDA driver's threads. At 3 and 2 threads: 7 of 8 runs at 4.53-4.54 ms and
one mild outlier (4.9 ms) each; the steady state is the same at every thread count, since the pair style's host work is
now small. Use OMP_NUM_THREADS=2 on a 4-core host. Steady-state split per step (2 threads): model 3.64, edge filter
0.25, D2H 0.11, rest of the pair style ~0.1, LAMMPS between calls 0.44 ms.

## 4.15 Edge compaction without a host round trip — measured loss (opt-in)

The pair style's `nonzero()` makes the CPU wait for the GPU once per step. The alternative (cumsum of the keep mask,
`index_copy` into a padding-filled `[2, max_edges + 1]` scratch with a dump column, the count copied to pinned memory
asynchronously and checked after the force copy, before any force is applied) builds the identical edge list (thermo
equal to the printed precision except last-digit round-off, `logs/sf.log`) but is slower (2 threads, 3 interleaved
runs): CsPbI3 10k 4.50 -> 4.55 ms, water 10.28 -> 10.59 ms per step. Filling, scattering and copying the 1.1 M-slot edge
buffer (~54 MB per water step) costs more than the CPU wait it removes; the GPU was busy during that wait anyway.
Opt-in: `TRACE_AOT_SYNC_FREE_FILTER=1`.
