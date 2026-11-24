# Tier 5.0 (MD-step profile) and 5.1 (symmetric first CG contraction), 2026-11-24, pc38

Plan and pass criteria: `../TIER5_PLAN.md`. The job (`logs/t5.sh`, `logs/t5.log`) waited until pc38's GPU had no
process, then ran from 08:30 GMT. Every timing line records `apps:[]`, meaning no other process was on the GPU.

## 5.1: correctness (exact, opt-in `--symmetric-cg`)

- CPU (`tests/test_cg_self_product.py`, 8 tests, float64): the merged product equals the original to 1e-13 in output
  and gradient. Mac suite: 203 passed, 36 skipped.
- GPU (pc38, `tests/test_generated_cg_gpu.py`, 13 passed): the symmetric kernel against the current generated
  kernel differs by 6.1e-7 in the output and 6.7e-7 in the gradient (bars 1e-6 and 1e-5). The force program and its
  package match.
- Exported packages (`logs/s51_*.export.log`) pass the export verification.
- `compare_packages.py` against the current package (relative max differences):

| system | energy | forces | virial |
|---|---:|---:|---:|
| CsPbI3 10k (vs `d416_10k`) | 1.3e-11 | 2.8e-7 | 2.4e-9 |
| water (vs `w1_water`) | 3.3e-9 | 5.7e-7 | 1.3e-7 |

## 5.1: speed (LAMMPS Kokkos MD, ms per step, median of 3 interleaved repeats, idle GPU)

| system | current | symmetric | gain |
|---|---|---|---:|
| CsPbI3 10240 | 4.04 (4.13, 4.03, 4.04) | **3.93** (3.93, 3.93, 4.05) | 2.6% |
| CsPbI3 20480 | 7.87 (7.87, 7.88, 7.87) | **7.64** (7.64, 7.64, 7.64) | 3.0% |
| water 11664 | 10.12 (10.31, 10.12, 10.12) | **9.98** (9.98, 9.98, 9.99) | 1.4% |

Logs: CsPbI3 in `logs/t2.log` and `logs/log.t2_*`; water in `logs/t5.log` and `logs/log.t_*_water_*`. The first
CsPbI3 attempt in `t5.log` failed on a wrong package file name in the script (`s51_cs10k.pt2` for `s51_10k.pt2`).
It was rerun on the same idle GPU at about 08:40.

The plan estimated about 0.2 ms at 10k; 0.11 ms was measured. The cost model counted 1.51x fewer multiply-adds in
the forward kernel. The three CG kernels (forward, grad_a, grad_b) took about 0.44 ms per call at 10k before
(`prof50_cs10k_cuda_gpu_kern_sum.csv`), so the measured saving is about a quarter of them, not a third. This kernel
profile has not been repeated for the symmetric package.

## 5.0: where the MD step's time goes (Nsight Systems, whole LAMMPS run, current packages)

`gaps2.py` on the last 100 model calls (`logs/prof50_*`; the `.sqlite` and `.nsys-rep` files stay on pc38 in
`/home/bp443/pa483/tmp/t5/`). With 154 kernels per call:

| system | ms/step under nsys | GPU busy | GPU idle | idle between calls | idle inside a call |
|---|---:|---:|---:|---:|---:|
| CsPbI3 10k | 4.36 | 3.72 (85%) | 0.64 | 0.05 | 0.59 |
| water | 10.26 | 9.89 (96%) | 0.37 | 0.06 | 0.31 |

Reading:
- The host-side work between model calls (integration, neighbour check, the LAMMPS side of the pair style) costs
  only about 0.05 ms per step. Step 5.3 has almost nothing to win, so it is dropped.
- The idle time sits in the small gaps between the roughly 154 kernels of one model call. Nsight inflates launch
  gaps: the step takes 4.36 ms under nsys against 4.04 ms without. Without nsys the in-call idle time is therefore
  at most about 0.3 ms per step at CsPbI3 10k (4.04 - 3.72). That bound assumes the kernel times are unchanged,
  which is not checked. Fewer kernels per call would recover part of it. CUDA graphs (4.7) did not.
- Largest kernels at CsPbI3 10k, per call: fused edge forward `_fwd` 0.65 ms; the small node GEMMs (magma/cutlass)
  about 0.75 ms; CG 0.44 ms; edge backward `_bwd` 0.30 ms; attention 0.20 ms. Water: `_fwd` 2.42 ms, `_bwd` 1.55 ms,
  attention 1.05 ms, CG 0.52 ms.

## 5.4: pair-symmetric edge evaluation, prototyped and DROPPED (measured)

Question: per neighbour pair, evaluate the geometry, the spline interval and Y_l once and scatter into both
receivers. Is that faster than the current fused edge forward?

What reading the kernels showed first:
- The edge feature is g_{species of the sender}(r) Y(direction) (`fused_edges.py`). For a mixed-species pair the two
  directions read different spline rows. On the real lists 45.3% of water's pairs and 57.2% of CsPbI3's are mixed.
- Pairs exist only where both ends are local atoms: 82.0% of water's edges and 91.3% of CsPbI3's. The edges with a
  ghost sender stay single.
- The current kernel avoids most atomics through block-end sums over receiver-grouped edges (tier 4.11). A pair's
  second end cannot be grouped.

Prototype: `tools/speed/bench_pair_edges.py`.
- Inputs: the real LAMMPS edge lists (`inputs/water_11664.pt`, `inputs/cspbi3_10240.pt`) and the water model's real
  spline table (3069 x 4 x 46; blocks 16/8/4). The CsPbI3 geometry was also run with the water table; only the
  table's values differ, not its size.
- Every pair was matched to its mirror (443,748 pairs in water, 89,175 in CsPbI3; max |v1 + v2| = 0).
- Before any time was reported, the prototype's output equalled the current kernel's to <= 6.4e-7 relative.
- Pre-registered bar: build only if paired <= 0.85 x current on water for W = 1 and W = 2. Timing: pc38, idle GPU,
  median of 5 x 50 launches. Logs in `logs/t54/`.

| ms | water W=1 | water W=2 | CsPbI3 W=1 | CsPbI3 W=2 |
|---|---:|---:|---:|---:|
| current kernel, all edges | 0.805 | 1.538 | 0.279 | 0.457 |
| best pair version (pairs + current kernel on the single edges; 18 launch configurations swept) | 1.359 | 2.596 | 0.333 | 0.531 |
| ratio | **1.69** | **1.69** | **1.19** | **1.16** |

The bar fails on every case, so 5.4 is dropped.

Cause, by two diagnostic variants of the pair kernel alone (BLOCK 16, 4 warps; wrong physics, timing only):

| ms | water W=1 | water W=2 | CsPbI3 W=1 | CsPbI3 W=2 |
|---|---:|---:|---:|---:|
| pair kernel, correct (second end scattered to row j) | 1.050 | 2.114 | 0.204 | 0.403 |
| second end added to the grouped row i instead | 1.052 | 1.994 | 0.205 | 0.383 |
| no second end | 0.553 | 0.617 | 0.113 | 0.120 |

Scattering is not the cost: adding the second end to the grouped row is just as slow. The cost is the second set of
per-edge atomic adds, one per channel per edge. It is larger than the geometry and spline work the pairing shares.
So the edge forward on this GPU is limited by atomic throughput where it cannot use block sums, not by arithmetic.
The backward shares the same structure (grad_out gathered at both ends), so it was not prototyped. That is an
inference, not a measurement.

Not done: Nsight Compute. Its counters are not accessible to users on pc38 (`ERR_NVGPUCTRPERM`,
`logs/t54/ncu_water.out`), and enabling them is a root setting.

## Accuracy check of the deployed programs, both systems (2026-11-24)

The user asked, before more speed work, whether the speed-ups lose accuracy, with checks on both CsPbI3 and water.
Scripts: `tools/speed/check_spline_accuracy.py` (check A, Mac, float64) and `tools/speed/compare_with_exact.py`
(check B, pc38 GPU, idle). Logs in `logs/accuracy/`. Both sets of bars were written into the scripts before the runs.

Geometries:
- water: 6 frames of `training_examples/water_ccsd/train.xyz` (bulk 768 atoms: frames 55, 150, 393; bulk 1536:
  345; clusters of 12 and 3 atoms: 266, 207). Closest pairs 0.86-0.99 A, all inside the spline range (>= 0.5 A).
- CsPbI3: the benchmark inputs `cspbi3_640` and `cspbi3_10240`. Closest pairs 3.04 and 2.80 A.
- Models: the benchmarked water model (`water_ccsd_june_projected.pt`) and `model_h100.pt`.

### A. Radial splines alone (the one approximation): float64, spline program vs exact program

Bars: |dE| <= 1e-6 eV/atom, max |dF| <= 1e-4 eV/A, virial <= 1e-6 relative. **All 8 inputs pass at 1024 and 2048
knots.** Worst case at 1024 knots (the deployed setting):

| system | max abs dF (eV/A) | abs dE (eV/atom) | virial (rel) |
|---|---:|---:|---:|
| water (6 frames) | 2.5e-6 | 9.5e-10 | 4.5e-7 |
| CsPbI3 (2 inputs) | 2.3e-7 | 3.9e-11 | 7.3e-7 |

- CsPbI3 10240 gives 8.25e-12 / 2.30e-7 / 7.44e-9, which reproduces Tier 3's record of 2026-11-19 (8.3e-12 / 2.3e-7
  / 7.4e-9). That is an independent check of the new script.
- Water's spline force error is about 10x CsPbI3's (steeper radial functions at O-H distances), still 40x inside the
  bar.
- Convergence, 1024 -> 2048 knots: energies fall 14-16x (h^4), forces 7.6-9.3x (h^3; 40.8x for the 3-atom cluster).
  The script printed "h^4 expects 16" for the forces. That expectation was mine and it was wrong: forces are the
  spline's derivative, and the derivative of a cubic Hermite interpolant converges as h^3. The measured rates are
  the correct ones. Tier 3's README says "~h^4" for all quantities, which is imprecise for forces.

### B. The deployed float32 GPU packages vs the exact float64 model (everything at once)

The same graphs as A, padded to each package's capacity. This covers float32 arithmetic, the splines and every
fused or generated kernel. Bars: |dE| <= 1e-5 eV/atom, max |dF| <= 1e-4 eV/A, virial <= 1e-5 relative.
**All 16 comparisons pass.** Worst case per package:

| package | system | max abs dF (eV/A) | abs dE (eV/atom) | virial (rel) |
|---|---|---:|---:|---:|
| `d416_10k` (benchmarked, before 5.1) | CsPbI3 | 1.65e-6 | 1.06e-6 | 5.05e-6 |
| `s51_10k` (5.1 symmetric) | CsPbI3 | 1.89e-6 | 1.06e-6 | 5.17e-6 |
| `w1_water` (benchmarked, before 5.1) | water | 6.65e-6 | 1.44e-7 | 6.03e-6 |
| `s51_water` (5.1 symmetric) | water | 7.12e-6 | 1.59e-7 | 5.84e-6 |

Reading:
- The deployed programs reproduce the exact float64 model to about 1e-6 relative in the forces (max abs dF / max
  abs F: 1.0e-6 CsPbI3, 1.2e-6 water).
- In water, float32 accounts for most of that: about 7e-6 eV/A in total, of which the splines contribute about
  2e-6 (A).
- 5.1 leaves the error unchanged: the symmetric and the previous packages differ from the exact model by the same
  amount, within float32 round-off.
- The tightest margin is the virial: 6.0e-6 against 1e-5 (1.7x) in water, 5.2e-6 (1.9x) for CsPbI3 640. The CsPbI3
  energy error of 1.06e-6 eV/atom is the float32 rounding of a per-atom energy of about 32 eV (eps32 x 32 eV =
  3.8e-6).
- Not covered: the 11664-atom water benchmark cell itself (1.08 M edges). Its float64 reference was not attempted,
  because I expected it would not fit in the Mac's 16 GB with gradients; that is an estimate, not tested. The 768- and
  1536-atom bulk frames are the same liquid.

## C. LAMMPS end to end vs the training code's model (pc38, 2026-11-24)

The user asked for the end-to-end check in LAMMPS on pc38's GPU.
- Reference: `flashace.calculator.TransformersACECalculator` in float64. This is the model as trained, with none of
  the export rewrites, splines or kernels. It was evaluated on atoms read back from the very data file LAMMPS reads.
- LAMMPS: `run 0` on pc38 (idle GPU), with both pair styles (Kokkos, CPU-side driver) and both packages (before
  and after 5.1).
- Structures: the same 6 water frames, plus CsPbI3 640 atoms (`data.CPI`) as is and rattled by 0.1 A (seed 1428).
  The 10240-atom reference was killed for lack of memory on the Mac (exit 137): the training calculator with stress
  in float64 needs more than 16 GB there.
- Script: `tools/speed/lammps_end_to_end.py`; LAMMPS input and run script in `logs/e2e/`. Pressure-sign convention
  checked: the opposite sign gives a relative difference of 2.0.
- Pre-registered bars: |dE| <= 1e-5 eV/atom, max |dF| <= 1e-4 eV/A, pressure <= 1e-5 relative.

Result (`logs/e2e/e2e_score.log`):
- CsPbI3 passes all 8 runs: max abs dF 1.16e-5 eV/A (max |F| 2.08), dE 1.08e-6 eV/atom, pressure 9.8e-6 relative.
- **Water fails the bars on 3 of 6 frames, identically in all 4 combinations.** Worst: max abs dF 1.23e-4 eV/A on
  frame 393 (max |F| 6.07), pressure 2.9e-5 relative on frame 55.

Diagnosis (each step a test that could have refuted the claim before it):
1. Not the speed-ups: Kokkos and CPU style, before and after 5.1, give the same error to 3 digits. Check B, the
   package against the exact export program on the same frames, found <= 7.1e-6.
2. The export program's exact float64 form against the calculator, frame 393 (`model_vs_export.py`): 1.9e-5 eV/A.
   This is the float32 softmax inside the model, which both share. It is too small to explain 1.2e-4.
3. Hypothesis: the float32 position interface. The pair style passes absolute positions and the cell in float32
   (`lammps/pair_style/pair_transformers_ace_aot.cpp`, `static_cast<float>(x[i][k])`).
   - First test, positions rounded to float32 in the reference (`--round32`, `logs/e2e/e2e_score32.log`): the errors
     did not shrink. It did not reproduce LAMMPS's rounding, because LAMMPS wraps atoms into the box and builds
     each ghost as x + L in double before the cast.
   - Second test, decisive (`lammps_like_f32.py`, `logs/e2e/diagnosis.log`): the exact float64 export model on
     exactly LAMMPS's float32 inputs (wrapped atoms, ghosts formed in double and then cast).

| frame | exact model on LAMMPS's float32 coordinates vs LAMMPS | same vs calculator on unrounded positions |
|---|---:|---:|
| 393 (768 atoms) | 7.0e-6 | 1.22e-4 |
| 55 (768 atoms) | 4.3e-6 | 8.6e-5 |
| 266 (12-atom cluster in a 200 A box) | 2.7e-6 | 7.2e-5 |

Conclusion:
- Given its own input coordinates, LAMMPS reproduces the exact model to float32 round-off (<= 7e-6 eV/A).
- The 7e-5 to 1.2e-4 eV/A in water is the model's force response to the float32 rounding of absolute coordinates,
  about 1e-6 A at 10-30 A and 1.5e-5 A near the 200 A edge of the cluster box. Stiff O-H bonds turn it into force.
- It comes from the pair style's float32 position interface, which predates the speed work. The splines, the kernels
  and 5.1 do not cause it.
- Size: about 2e-5 of the largest force. The model's own error against its CCSD training data is 0.127 eV/A, about
  1000x larger. The NVE runs are unaffected at the measured level (`../benchmark_water/`).
- It still fails the bar written beforehand, and it is recorded as a failure.
- Fix (not done): edge vectors in float64 before the cast. In the pair style that means r_ij = x_j - x_i (+ shift)
  in double, or positions relative to each local atom. This changes the package interface or the pair style;
  it is the user's decision.

## D. Fix: edge vectors at the precision of the distance (2026-11-24, at the user's request)

The fix, in `lammps/pair_style/pair_transformers_ace_aot.{h,cpp}` and `KOKKOS/pair_transformers_ace_aot_kokkos.{h,cpp}`
(header comment there). No package was re-exported. The package forms r_ij = pos[j] - pos[i] + shift_ij @ cell in
float32, and LAMMPS always sent shift = 0.
- The pair style keeps the float32 positions. Per atom it forms the rounding residual delta_i = x_i - float32(x_i)
  and phi_i = delta_i @ inverse(cell32). It passes shift_ij = phi_j - phi_i.
- Then pos[j] - pos[i] is exact in float32 (both lie on the same rounding grid), and shift @ cell32 = delta_j -
  delta_i. The edge vector equals x_j - x_i up to one float32 rounding at the scale of |r_ij|.
- Forces (d/dpos) do not depend on the shift; the virial uses the corrected vector.
- The cutoff test's margin now grows with the largest coordinate. The fixed 1e-4 A of Tier 4.13 was below the
  float32 rounding of coordinates beyond about 800 A.
- `TRACE_AOT_FLOAT32_EDGES=1` restores the previous behaviour.
- On pc38: the previous sources are in `lammps-trace/backup-20261124/` and the previous binaries are
  `lmp.pre-20261124`. The first implementation (below) is kept as `backup-20261124-fix1/` and `lmp.fix1-20261124`.

Pre-registered (before the build):
- F1: water passes the section C check on all frames, both styles, both packages.
- F2: CsPbI3 still passes.
- F3: the 12- and 3-atom clusters translated by (150, 150, 150) A pass (a new test, red on the old binaries).
- F4: MD speed within 1% of the old binaries.
Logs in `logs/fix/`.

Red test (old binaries, `e2e_trans_red.log`): the translated clusters fail, with max abs dF 4.42e-4 eV/A and
pressure 2.36e-4.

| check (worst over all runs) | old binaries | fix, first version | fix, final | bar |
|---|---:|---:|---:|---:|
| F3 translated clusters, max abs dF (eV/A) | 4.43e-4 | 4.25e-6 | 4.26e-6 | 1e-4 |
| F1 water (24 runs), max abs dF (eV/A) | 1.23e-4 | 7.59e-6 | 7.37e-6 | 1e-4 |
| F1 water, pressure (rel) | 2.9e-5 | 7.0e-6 | 6.5e-6 | 1e-5 |
| F2 CsPbI3 (8 runs), max abs dF (eV/A) | 1.16e-5 | 1.40e-6 | 1.40e-6 | 1e-4 |
| F2 CsPbI3, pressure (rel) | 9.8e-6 | 5.9e-6 | 6.0e-6 | 1e-5 |

- With `TRACE_AOT_FLOAT32_EDGES=1`, the fixed binaries reproduce the old failure to 3 digits (4.42e-4 / 4.43e-4).
  So the fix is what makes the difference.
- With the fix, LAMMPS reproduces the training code's float64 model to float32 round-off. The error no longer
  depends on where the atoms sit.

F4, speed (ms per MD step, median of 3 interleaved repeats, idle GPU in every run; s51 packages):

| system / style | old | fix, first version | change | old | fix, final | change |
|---|---:|---:|---:|---:|---:|---:|
| CsPbI3 10k, Kokkos | 3.939 | 4.043 | +2.6% | 3.937 | 3.963 | **+0.7%** |
| CsPbI3 20k, Kokkos | 7.639 | 7.778 | +1.8% | 7.642 | 7.686 | **+0.6%** |
| water, Kokkos | 9.993 | 10.454 | +4.6% | 9.998 | 10.069 | **+0.7%** |
| CsPbI3 10k, CPU style | 4.400 | 4.527 | +2.9% | 4.522 | 4.504 | -0.4% |
| CsPbI3 20k, CPU style | 8.745 | 8.934 | +2.2% | 8.738 | 8.931 | **+2.2%** |
| water, CPU style | 10.136 | 10.720 | +5.8% | 10.164 | 10.428 | **+2.6%** |

- The first version computed (delta_j - delta_i) @ inverse per edge in five torch passes, and failed F4 everywhere.
- The final version forms phi per atom where the positions are written. Per edge only phi_j - phi_i is left: one
  Kokkos kernel, or two gathers and a subtraction in the CPU style.
- Kokkos (the production style) passes F4 at +0.6-0.7%.
- **The CPU style fails F4 on CsPbI3 20k and water (+2.2%, +2.6%).** Its repeats also scatter more (old water 10.15
  to 10.59). Its per-edge work is three torch kernels, and it has no Kokkos kernel to fuse them into.

F5 (added after F4, before the NVE run): water NVE, 10 ps at 0.5 fs, the `benchmark_water` protocol. The bars were
fluctuation within 20% of 2.80 micro-eV/atom, and drift within 2 SE of +187 +- 136 micro-eV/atom/ns. Run with the
first version (logs `log.nve_*`; drift +- SE in micro-eV/atom/ns, fluctuation in micro-eV/atom):

| binary | run | drift | fluctuation |
|---|---|---:|---:|
| old | seed 1428, `benchmark_water` run (2026-11-23) | +187 +- 136 | 2.80 |
| old | seed 1428, rerun | +444 +- 168 | 2.70 |
| old | seed 2718 | +503 +- 151 | 3.37 |
| fix | seed 1428 | +566 +- 118 | 2.59 |
| fix | seed 1428, rerun | +568 +- 124 | 3.11 |
| fix | seed 2718 | +498 +- 139 | 2.95 |

- **F5 as written fails on the drift:** +566 against +187, a difference of 380 against 2 combined SE = 360. The
  fluctuation passes.
- The repeats show that the bar was set against a low run. The old binary alone gives +187 to +503. The means are
  378 +- 98 (old) and 544 +- 23 (fix), so their difference, 166 +- 101, is 1.6 sigma: not resolved.
- The fix makes energy and forces more consistent, not less: the energy now sees x_j - x_i, and the forces are its
  gradient.
- This also corrects `../benchmark_water/README.md`. Its +187 is the low end of the old binary's own spread, so its
  reading that the drift falls about 3x at 0.25 fs rests on one low run.

## E. Tier 5.7: attention value maps, output map and layer scale as one matrix (2026-11-24)

The user asked for the small per-atom matrix products next ("yes, start on the small matrix products").

What the measurement and the code showed first:
- The per-atom chain at CsPbI3 10k spends about 0.75-0.8 ms per step in about 22 cuBLAS calls (5.0 profile). In
  FLOPs, the largest single product is the attention's out_proj, [N, 240] @ [240, 240], forward and backward.
- In the folded attention forward, update = out_proj(sum_h V_h(a_h) / heads) * s. V_h and out_proj are bias-free
  linear maps (DenseExportableLinear) and s is the frozen layer scale. Nothing nonlinear lies between them.

The rewrite (exact up to summation order; NEW-TO-TRACE in this export, plain linear algebra):
- M = [V_0; V_1] @ W_out @ diag(s) / heads is built once at export, in float64.
- update = [a_0 | a_1] @ M: one [N, 120] @ [120, 240] product replaces two [N, 60] @ [60, 240] and one
  [N, 240] @ [240, 240].
- That removes about 2.4 of the roughly 6.8 GFLOP of per-atom matrix work per step at 10k (estimate from shapes).
- Opt-in: `--merged-value-out` / `make_aot_compatible(merged_value_out=True)`. It needs dense_node_maps and
  fold_attention.

Tests, written first and red (`tests/test_aot_merged_value_out.py`, 4 tests):
- energy, forces and virial equal the program without the merge to 1e-12 relative in float64, alone and with every
  other rewrite, with a non-uniform layer scale;
- the matrix has shape [heads * D_in, D_out];
- the option refuses to run without its prerequisites.

Two deliberate mutations are caught: a dropped layer scale (relative error 7.6e-2) and swapped head blocks (1.3e-1).
Mac suite: 207 passed, 36 skipped.

On pc38 (idle GPU in every run; `logs/t57/`):
- Exports pass their verification.
- Against the s51 packages: forces 2.8e-7 (CsPbI3 10k) and 5.0e-7 (water) relative; energy 2.7e-11 and 6.7e-9.
- Against the exact float64 model (check B, same bars): all 8 pass. Worst max abs dF 1.66e-6 eV/A (CsPbI3) and
  6.5e-6 eV/A (water), the same as s51.

LAMMPS MD, ms per step, median of 3 interleaved repeats. The s51 package is 5.1 alone; s57 adds 5.7. Both use the
fixed binaries of section D.

| system | style | s51 | s57 | change |
|---|---|---:|---:|---:|
| CsPbI3 10240 | Kokkos | 3.958 | **3.629** | -8.3% (-0.33 ms) |
| CsPbI3 10240 | CPU style | 4.611 | 4.190 | -9.1% |
| CsPbI3 20480 | Kokkos | 7.686 | **6.979** | -9.2% (-0.71 ms) |
| CsPbI3 20480 | CPU style | 8.929 | 8.179 | -8.4% |
| water 11664 | Kokkos | 10.069 | **9.691** | -3.7% (-0.38 ms) |
| water 11664 | CPU style | 10.419 | 10.165 | -2.4% |

- The gain at 10k (0.33 ms) matches the 0.2-0.3 ms estimated from the FLOPs; at 20k it is about twice that.
- Cumulative for TRACE Kokkos on idle pc38, from the timings of `../benchmark_timing_pc38/` and `../benchmark_water/`:
  CsPbI3 10k 4.03 -> 3.63 ms, CsPbI3 20k 7.85 -> 6.98, water 10.27 -> 9.69. This includes the +0.7% of the
  edge-vector fix. These are measurements on different days, compared with each other.

## F. Tier 5.2: per-path evaluation order of the generated CG kernels (2026-11-24)

Correction of section 5.1's reading first. The kernel table of the 5.0 profile has 264 launches of each generated CG
kernel in 132 calls: both contractions use one kernel name, since the digest omits the weights. So "0.44 ms per call"
there is per contraction. The two contractions together took about 0.89 ms per call at CsPbI3 10k, 24% of the GPU
busy time.

Cost model (`cg2_cost.py`, multiply-adds per row).
- The generated kernel ("x", Tier 4.4b) builds X_k = sum_ij C (a_i outer b_j), then X_k @ W with W padded to >= 16
  columns. `tl.dot` in IEEE mode runs on FP32 FMA, so the padding is real work.
- For 16x0e+8x1o+4x2e the second contraction costs 41,120 per row. Without the padding it would be 20,960.
- Two other exact orders, with tl.dot's padding counted:
  - za: z_i = a_i @ W[u, (v w)], then b through C elementwise;
  - zb: the same with b first.
- The cheapest order per path costs 16,352 (2.51x fewer). The z-orders win on the paths with a 16-channel scalar
  input, where the dot has K = 16 and nothing is padded.

Code (`cg_codegen.py`): `path_costs`, `choose_orders`, `reference_bilinear_strategy` and the emitter's za / zb branches.
- An output component reached by paths of different widths falls back to the existing atomic store.
- Opt-in: `--cg-strategy auto` / `make_aot_compatible(cg_strategy="auto")`. 'x' keeps the 4.4b kernel names, so
  existing caches stay valid.

Tests (written first, red on an import error):
- `tests/test_cg_strategies.py` (3 tests): every order equals x to 1e-13 in float64, for the forward and both
  transposed products of both contractions. The cost model never picks a costlier order. The 'auto' source parses
  and has its own kernel name.
- GPU (`tests/test_generated_cg_gpu.py`, 11 passed on pc38): 'auto' vs the dense path, 7.3e-7 (output) and <= 8.3e-7
  (gradients) for B(a, b); 4.5e-7 and 4.7e-7 for the merged self-product (bars 1e-6 and 1e-5). The force program and
  its package match.

Kernel benchmark (`tools/speed/bench_cg_strategy.py`). Pre-registered: adopt only if the second contraction's
forward + backward is >= 20% faster at 10241 rows.
- The first protocol (`logs/t52/gpu_tests_and_first_bench.log`: autograd, 5 warm-up calls, cases in sequence) is
  rejected. Identical kernels came out 3x apart (contraction 1 'x' fwd+bwd 2.208 ms against contraction 0 'x'
  0.672 ms, same shapes), with the GPU clock rising from 2595 MHz during the first cases.
- The protocol used for the decision (`--kernels`, `logs/t52/kernels.log`): the forward and backward ops called
  directly, a 50-call warm-up, every case once per round, median of 7 rounds of 100 launches. SM clock 2595 -> 2782
  MHz across the runs; ranges within about 1%.

| 10241 rows, ms | x fwd | x bwd | auto fwd | auto bwd | fwd+bwd auto/x |
|---|---:|---:|---:|---:|---:|
| contraction 1, B(C1, A) | 0.143 | 0.286 | 0.110 | 0.217 | **0.761** |
| contraction 0, B(A, B) (unmerged) | 0.143 | 0.288 | 0.109 | 0.215 | 0.752 |
| contraction 0, merged B(A, A) (5.1) | 0.099 | 0.217 | 0.098 | 0.182 | 0.887 |

At 20481 rows the ratios are 0.739, 0.732 and 0.851. **The bar passes (23.9% faster at 10241).**

Package and MD (pc38, idle GPU in every run; `logs/t52/t52.log`). Packages `s52` = the s57 flags + `--cg-strategy auto`.
- Exports pass their verification.
- Against s57: forces 2.5e-7 (CsPbI3 10k) and 5.7e-7 (water) relative.
- Against the exact float64 model (check B): all 8 pass. Worst max abs dF 1.65e-6 (CsPbI3) and 6.65e-6 eV/A (water),
  the same as before.

| ms per MD step, median of 3 interleaved | style | s57 | s52 | change |
|---|---|---:|---:|---:|
| CsPbI3 10240 | Kokkos | 3.627 | **3.450** | -4.9% (-0.18 ms) |
| CsPbI3 10240 | CPU style | 4.195 | 4.029 | -4.0% |
| CsPbI3 20480 | Kokkos | 6.973 | **6.629** | -4.9% (-0.34 ms) |
| CsPbI3 20480 | CPU style | 8.210 | 7.825 | -4.7% |
| water 11664 | Kokkos | 9.698 | **9.466** | -2.4% (-0.23 ms) |
| water 11664 | CPU style | 10.084 | 9.880 | -2.0% |

The estimate from the kernel benchmark was 0.14 ms at 10k; 0.18 ms was measured.
