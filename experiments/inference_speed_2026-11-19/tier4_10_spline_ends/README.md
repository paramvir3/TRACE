# Tiers 4.10 and 4.11 — spline lookup kernel, block-end sums for dense neighbourhoods (2026-11-20, pc10)

pc10 (RTX 5060 Ti), GPU otherwise idle in every run (process lists in the logs: empty). float32, IEEE arithmetic.
Base: tier 4.9 (generated CG, strain on the edge vector, device edges, tuned edge launches).

## 4.10 Spline lookup in Triton (kept, default with `--fuse-edges`)

The attention channels of `RadialSplineTable` (edge keys and radial bias, 18 of 46 for the H100 model) were evaluated by
Inductor as a gather of `[E, 4, 18]` coefficients (78 M floats on water) followed by Horner. `trace_aot::spline_lookup`
(`fused_edges_triton._spl_fwd` / `_spl_bwd`) does the same arithmetic per edge from the table; backward
`grad * p'(t) / step` where `r <= r_max` (torch.clamp's gradient). Test `test_triton_spline_lookup_matches_the_table`:
value 1e-6, derivative 1e-5 relative, including r beyond r_max, at r_max, at r_min and below.

## 4.11 Block-end sums (kept, chosen by degree)

In `_fwd`, the edges of the block's first and last receivers are summed in the block and written with one atomic per
channel; the edges of receivers in between keep per-edge atomics. Exact for any edge order (tests for grouped and random
order). Used when edges >= 32 x output rows (`ENDS_MIN_DEGREE`, fixed at export; water ~93 per row), at 32 edges and
1 warp per program. Kernel sweep (`tools/speed/bench_ends.py`): water size W = 1 1.303 -> 0.872 ms, W = 2
2.425 -> 1.756 ms; CsPbI3 size (19 per row) it loses (0.233 vs 0.240, 0.400 vs 0.415 ms), so there the plain kernel
stays.

## Model call (ms per call; `logs/q410`, `logs/q411`)

| system | 4.9 | + 4.10 | + 4.11 |
|---|---:|---:|---:|
| CsPbI3 10,240 | 4.11 | 3.67 | 3.69 |
| CsPbI3 20,480 | 8.40 | 7.54 | — |
| water 11,664 | 13.51 | 11.54 | **9.47** |

Package vs eager: forces ≤ 8.2e-7, virial ≤ 7.7e-8 relative.

## LAMMPS MD (ms per step = Loop time / 100; `logs/log.q41*`)

| system | 4.9 (d49) | 4.10 (d410) | **4.11 (d411)** | Symmetrix float32 (pc10) | Symmetrix float32-mixed (pc10) |
|---|---:|---:|---:|---:|---:|
| CsPbI3 10,240 | 5.51 | 5.05 | **5.05** | 12.06 | 10.56 |
| CsPbI3 20,480 | 10.73 | 9.89 | **9.84** | 23.55 | 21.18 |
| water 11,664 | 16.03 | 14.18 | **11.46** | 33.57 | 28.59 |

TRACE (d411) against Symmetrix-MACE on the same GPU: float32 2.39x, 2.39x, 2.93x; float32-mixed 2.09x, 2.15x, 2.49x.
Against the start of the work (origin/main package in MD, 90.9 ms at 10,240 CsPbI3 atoms): 18.0x.

## Profile after 4.10 (`logs/q410*.kern.csv`, before 4.11)

CsPbI3 10k, 3.59 ms device time: edge forward 0.63, CG 1.02 (gb 0.43, ga 0.30, fwd 0.29), small node GEMMs (magma x12)
0.43, edge backward 0.27, cutlass x6 0.26. Water, 11.43 ms: edge forward 4.48 (now ~2.6 after 4.11), edge backward
1.47, CG 1.18, attention softmax and its backward ~1.2, node GEMMs ~0.8.
