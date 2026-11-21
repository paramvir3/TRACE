# Step 3a: timing on an idle GPU (pc38, 2026-11-22 21:22-21:38 GMT)

Machine: phy-tcm-pc38, NVIDIA GeForce RTX 5060 Ti (16 GB), driver 615.71.09. The user paused their GRACE jobs
before the run; every one of the 36 runs logged no other process on the GPU (`apps:[]` in `logs/h2h.log`), with
CPU load 0.85-2.25.

Protocol: `logs/h2h.sh`, the pc10 head-to-head of `../kokkos_pair_style/` with the float64-energy packages
(`d416_*`, step 1). Each run: 30 warm-up steps, then 100 timed MD steps (LAMMPS "Loop time"); 3 repeats, all
systems and codes interleaved. TRACE: `transformers_ace/aot` (CPU style, 2 OpenMP threads) and
`transformers_ace/aot/kk` (Kokkos, `newton on neigh half`). Symmetrix MACE: Kokkos, float32 and float32-mixed,
MACE-MP-0b3-medium.

ms per MD step, median of 3 (range in brackets):

| system | atoms | TRACE CPU style | TRACE Kokkos | Symmetrix float32 | Symmetrix float32-mixed | Kokkos vs float32 | Kokkos vs mixed |
|---|---:|---:|---:|---:|---:|---:|---:|
| CsPbI3 | 10240 | 4.49 (0.00) | **4.03** (0.01) | 12.11 (0.09) | 10.62 (0.02) | 3.00x | 2.64x |
| CsPbI3 | 20480 | 8.96 (0.05) | **7.85** (0.01) | 23.51 (0.03) | 21.36 (0.14) | 2.99x | 2.72x |
| water (cost test) | 11664 | 10.38 (0.34) | **10.10** (0.01) | 33.46 (0.18) | 28.49 (0.05) | 3.31x | 2.82x |

- TRACE Kokkos at 2 fs: 42.9 ns/day (10240 atoms), 22.0 ns/day (20480 atoms).
- Reproducibility: the Symmetrix float32 numbers repeat its earlier pc38 measurement (12.14 / 23.64 / 33.77 ms)
  to within 1%; the TRACE Kokkos repeats spread by at most 0.3%
  (the CPU style by up to 3.3%, on water).
- pc10 (GPU shared with another user's job, `../kokkos_pair_style/README.md`) gave 4.30 / 8.22 / 10.37 ms for
  TRACE Kokkos; the idle pc38 is 4-6% faster for TRACE and the same for Symmetrix.
- Water is a cost test only: the TRACE checkpoint is CsPbI3-only (H and O untrained), so the cost is real but the
  water dynamics are not (`../benchmark_conservation/README.md`, amendment).
- Fairness: the two codes run different models (TRACE trained on CsPbI3; MACE-MP-0b3-medium, a foundation model
  over 89 elements). The comparison is the cost per step of each code's deployed model on the same GPU and the
  same structures, not of two architectures at equal size or accuracy.
