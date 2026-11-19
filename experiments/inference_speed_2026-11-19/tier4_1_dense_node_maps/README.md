# Tier 4.1: per-atom equivariant maps as dense matrix products (2026-11-19)

`make_aot_compatible(..., dense_node_maps=True)` / `aot_deploy --dense-node-maps` (exact up to summation order):
- every frozen `o3.Linear` (order_mix, value_proj, out_proj) is one dense `[N, D_in] @ [D_in, D_out]` with the
  block weights expanded at export (`DenseExportableLinear`);
- every shared-weight tensor product (the ACE contractions, 11 paths, 60 x 60 -> 60) is `(a outer b) @ T` with the
  dense bilinear table `T[3600, 60]` (`DenseExportableTensorProduct`); T is 12.6 % non-zero for the H100 model, so the
  dense form does ~8x more FLOPs in one well-shaped GEMM instead of many thin ones.

Why (measured before the change, `../profiles/`): 15.26 ms GPU time per call at 10,240 atoms in 447 kernel launches,
~75 % of it GEMMs; all matmul FLOPs (1.72 GFLOP forward) are per atom.

Exactness: float64 CPU on the real checkpoint against the original program: energy 7.1e-15 eV, forces 2.3e-15 eV/A,
virial 1.4e-13 eV; energies on the GPU bit-identical to the previous program at all four sizes.

Model program only (`bench_aot.py`, tcm-pc10; both with T1-T6 and 1024-knot splines):

| atoms | before ms | 4.1 ms | speed-up | GPU memory GiB |
|---:|---:|---:|---:|---|
| 640 | 2.23 | 0.74 | 3.0x | 0.049 -> 0.062 |
| 5,120 | 8.05 | 4.33 | 1.9x | 0.197 -> 0.276 |
| 10,240 | 15.38 | 8.54 | 1.8x | 0.354 -> 0.498 |
| 20,480 | 30.31 | 19.25 | 1.6x | 0.676 -> 0.960 |

LAMMPS MD against Symmetrix-MACE MP-0b3 medium (same GPU, same LAMMPS 30 Sep 2026, OMP_NUM_THREADS=6 for TRACE):

| system | TRACE 4.1 exact | TRACE 4.1 + splines | Symmetrix float32 | Symmetrix float32-mixed |
|---|---:|---:|---:|---:|
| CsPbI3 10,240 (NVE) | 11.74 | 10.15 | 12.06 | 10.56 |
| CsPbI3 20,480 (NVE) | 25.65 | 22.55 | 23.55 | 21.18 |
| water 11,664 (frozen) | 36.72 | 33.82 | 33.57 | 28.59 |

At 10,240 atoms TRACE is now faster than Symmetrix (exact: 1.03x over float32; splines: 1.04x over float32-mixed);
at 20,480 atoms and on water it is still behind (up to 1.18x). TRACE's time grows faster than linearly from 10k to
20k (10.15 -> 22.55 ms; model only 8.54 -> 19.25), Symmetrix's linearly: the next thing to diagnose.

NVE: thermo of the exact 4.1 program equal to the exact T6 program to the printed digits (pressure within run-to-run
noise); with splines equal to the Tier 3 program.

## The 20k scaling, diagnosed and fixed (same day)

Nsight at 10,240 vs 20,480 atoms (4.1 + splines): GPU time 8.90 -> 19.91 ms (2.24x). One kernel,
`magma_sgemmEx<...,0,0,6,3,5,3...>` (6 launches: the two CG products' dense GEMMs, forward and backward), went from
0.10 ms to 5.13 ms, 4.9 of the 5.1 ms excess over linear. Isolated timing of `[N, 3600] @ [3600, 60]` on tcm-pc10:
0.67 ms at 10,241 rows, 1.97 at 15,361, 2.47 at 20,481 (a slower cuBLAS kernel above ~10k rows); the transposed
problem `(T^T outer^T)^T` takes 0.57 / 0.94 / 1.42 ms. `DenseExportableTensorProduct` now stores `T^T` and uses that
orientation (exact; test `test_dense_tensor_product_multiplies_with_the_transposed_table`, red then green).

Model program: 10k 8.54 -> 8.18 ms, 20k 19.25 -> 16.99 ms (ratio 2.08). LAMMPS MD, same harness:

| system | TRACE exact | TRACE + splines | Symmetrix float32 | Symmetrix float32-mixed |
|---|---:|---:|---:|---:|
| CsPbI3 10,240 (NVE) | 11.51 | 9.80 | 12.06 | 10.56 |
| CsPbI3 20,480 (NVE) | 23.31 | 19.98 | 23.55 | 21.18 |
| water 11,664 (frozen) | 34.90 | 32.14 | 33.57 | 28.59 |

TRACE now beats Symmetrix on CsPbI3 at both sizes (exact vs float32: 1.05x and 1.01x; splines vs float32-mixed: 1.08x
and 1.06x) and scales linearly (9.80 -> 19.98 ms). On water it is 1.04x behind exact-vs-float32 and 1.12x behind
splines-vs-mixed. Thermo equal to the previous program to the printed digits.
