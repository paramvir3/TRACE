# Tiers 4.4b, 4.5, 4.6 — generated CG kernels, strain on the edge vector, segmented edge sums (2026-11-19)

Model program alone (AOTInductor package through the C++ loader LAMMPS uses), float32, IEEE arithmetic, H100 model
(`training/h100_run/model_h100.pt`), RTX 5060 Ti. Base flags of every run: species fold, attention fold, shared radial
basis, local rows, 1024-knot splines, dense node maps, fused edges (the 4.3a program).

## What changed

- **4.4b, generated Clebsch-Gordan kernels** (`transformers_ace/cg_codegen.py`, `--generated-cg`). One straight-line
  Triton kernel per tensor product, with only the non-zero CG entries baked in (the dense table is 12.6 % non-zero), then
  the learned channel maps as tensor-core `tl.dot`s. ~21k instead of 216k multiply-adds per atom per contraction; the
  outer product is never formed. Backward: the two gradients are themselves generated bilinear products (exact: the
  product is bilinear; grad_a is the product of (g, b) with C[k,j,i], W[w,v,u]; grad_b of (a, g) with C[i,k,j], W[u,w,v]).
  The first backward (one reduction per CG entry) is kept as `legacy_reduction_backward_source`: 1.11 ms per call at
  10,241 rows, 4x its forward. Register schedule: each path loads its own input columns and each output component is
  stored after its last path (spills fell from 436–12,000 to 12–208; `tune_cg.log` vs `tune_cg2.log`). Launch configs
  per kernel from `tune_cg2.log`: forward (16 rows, 4 warps) 0.280 ms, grad_a (16, 4) 0.282 ms, grad_b (16, 2) 0.203 ms.
- **4.5, strain applied once, to the edge vector** (`LAMMPSEnergyModel.strain_form = "edge"`, the new default;
  `"legacy"` kept). `edge_vec = (pos[s] - pos[r] + shift cell)(I + eps)` as a broadcast multiply-sum, exact by
  linearity. Removes the three skinny `[3, K] @ [K, 3]` cuBLAS products (K = atoms or edges) of the strain derivative
  (`sgemm_largek`, ~0.7 ms each on water in `t44b_w.kern.csv`).
- **4.6, segmented edge sums** (`fused_edges_triton.SEGMENTED`). One atomic per run of equal receivers via an in-block
  segmented scan. **Measured loss; off by default** (`TRACE_EDGE_SEGMENTED=1` turns it on).

## Precision (pre-registered before the first GPU run)

`tests/test_generated_cg_gpu.py`: IEEE kernel vs the dense path ≤ 1e-6 relative (output) and ≤ 1e-5 (gradients):
measured 5.3e-7 / 7.3e-7 / 7.6e-7. 3xTF32 vs IEEE ≤ 1e-5: measured 1.1e-6 / 9.7e-7 / 1.1e-6 (passes, but its backward
was slower in the first sweep; not used). CPU float64: factorised algorithm equals the dense table to 1e-13 and the
transposed products equal autograd to 1e-13 (`tests/test_cg_codegen_reference.py`). Strain form: equal to the legacy
form to 1e-12 in float64, no matrix product over the edge count in the graph (`tests/test_aot_edge_strain.py`, written
red first). 12 GPU tests passed on pc10.

## Timings — pc38, GPU otherwise idle (`ab38.log` records the GPU's process list before and after each run: empty)

| ms per call (median) | D: 4.3a (dense CG) | A: + generated CG | B: + edge strain | C: + segmented sums |
|---|---:|---:|---:|---:|
| CsPbI3, 10,240 atoms | 8.19 | 4.89 | **4.44** | 5.06 |
| CsPbI3, 20,480 atoms | 16.80 | 9.93 | **9.07** | 10.31 |
| water, 11,664 atoms (93 edges/atom) | 21.44 | 17.37 | **15.19** | 17.05 |

Package vs eager, relative max error, configuration B: forces 2.8e-7 (CsPbI3) / 7.0e-7 (water), virial 7.7e-8 / 1.2e-9
(the legacy strain form gave 3.9e-7 / 2.2e-7). The pc38 baseline D reproduces the pc10 4.3a numbers (8.14, 16.74,
21.31 ms). Best (B) against the 4.3a program: 1.84x, 1.85x, 1.41x; against the start of the speed work (76.7 ms at
10,240 CsPbI3 atoms): 17.3x.

## Invalid run

`invalid_contended_pc10/`: the first benchmark of the combined changes on pc10. Another user's GPU job started during it
(93 % GPU utilisation); its timings are not comparable and are not used. Its 12 test results stand (correctness does not
depend on contention).

## Profiler note

torch.profiler sees no CUDA kernels on pc10 since 2026-11-19 afternoon (`CUPTI_ERROR_INVALID_DEVICE`); kernel profiles
now come from Nsight Systems (`tools/speed/run_package.py` under `nsys profile --capture-range=cudaProfilerApi`).

## LAMMPS MD head-to-head — pc38, GPU otherwise idle (`lammps_pc38/`, `run_lammps_pc38.sh`)

Same inputs and binaries as `../head_to_head_symmetrix` (CsPbI3 NVE, frozen water; 100 timed steps; TRACE with
`OMP_NUM_THREADS=6`; Symmetrix-MACE with Kokkos CUDA, MACE-MP-0b3 medium). ms per step = Loop time / 100.

| ms per MD step | TRACE 4.3a | TRACE 4.4b+4.5 | **+ Tier 2b device edges** | Symmetrix float32 | Symmetrix float32-mixed |
|---|---:|---:|---:|---:|---:|
| CsPbI3, 10,240 atoms | 11.02 | 7.25 | **6.13** | 12.11 | 10.66 |
| CsPbI3, 20,480 atoms | 21.88 | 14.32 | **11.95** | 23.61 | 21.31 |
| water, 11,664 atoms | 29.86 | 25.97 | **17.98** | 33.85 | 28.72 |

TRACE (float32, IEEE) against Symmetrix float32: 1.98x, 1.98x, 1.88x; against Symmetrix float32-mixed: 1.74x, 1.78x,
1.60x. pc38 runs the same TRACE package ~8–13 % slower in MD than pc10 (host side; the model program alone agrees to
1 %), which is why both codes were rerun here rather than mixed with pc10 numbers.

**Tier 2b, device edges** (`lammps/pair_style/pair_transformers_ace_aot.cpp`; rebuilt in `~/pa483/lammps-trace/build-aot`,
previous binary kept as `lmp.tier2-2026-11-19`). LAMMPS's candidate pairs (cutoff + skin) go to the GPU once per
neighbour-list rebuild; each step sends only the float64 coordinates (0.3 MB for water instead of ~30 MB of int64
edges), and the cutoff test — the host's expression `(dx dx + dy dy) + dz dz < r_c^2`, in float64 — and an
order-preserving compaction (`nonzero`) run on the GPU. `TRACE_AOT_HOST_EDGES=1` restores the host filter. Pair-style
section timers (TRACE_AOT_PROFILE=1, water): host filter 6.93 + H2D 2.68 ms per step before; H2D 0.03 ms after.
Check against the host filter (`log.p38t2b_*_{dev,host}`): thermo output equal to the printed precision except the last
digit of PotEng / Press at float32 round-off, the same size as the run-to-run variation of one mode (water's step 0
re-printed within one host run: 739347.61 vs 739347.6); CsPbI3 temperatures equal to all printed digits through step
100. Not a bitwise check of the edge lists (the host may contract to FMA; a pair within an ulp of r_c could differ, and
its envelope weight there is ~0).
