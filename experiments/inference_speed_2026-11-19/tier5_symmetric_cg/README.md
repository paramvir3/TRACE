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

## G. Profile of the current program (5.1 + 5.7 + 5.2 + edge-vector fix), and what it ranks next (2026-11-24)

Nsight Systems on a whole LAMMPS Kokkos run, idle pc38, s52 packages (`logs/prof52/`). Per model call, kernel time by
category:

| category | CsPbI3 10k | water | launches |
|---|---:|---:|---:|
| fused edge forward `_fwd` (density W=1, attention W=2) | 0.65 ms | 2.41 ms | 2 |
| Inductor pointwise (`triton_poi_*`) | 0.53 | 1.66 | 81 |
| GEMMs (magma / cutlass / cuBLAS) | 0.52 | 0.61 | 17 |
| fused edge backward `_bwd` | 0.30 | 1.54 | 2 |
| CG kernels (fwd, ga, gb, both contractions) | 0.59 | 0.67 | 6 |
| attention logits `_att_fwd` + `_att_bwd` | 0.20 | 1.01 | 2 |
| Inductor reductions (`triton_red_*`) | 0.08 | 0.32 | 5 |
| ATen gathers and elementwise (`_scatter_gather`, `elementwise`) and cub select | 0.09 | ~0.77 | ~10 |
| Kokkos (LAMMPS and the pair style) | 0.05 | 0.11 | 15 |

- GPU busy: 3.10 of 3.74 ms per step at 10k under nsys, and 9.17 of 9.57 for water.
- Idle between model calls: 0.05 ms per step. Idle inside calls: 0.59 / 0.35 ms (nsys-inflated; at most 0.35 ms at
  10k without it).

Attribution, from one water step in time order (148 kernels):
- **Pair-style cutoff filter (ATen, every step):** two gathers of the candidate positions, the squared distances,
  `nonzero` (cub select) and the gather of the kept edges. About 0.65 ms per step in water.
- **Softmax glue inside the package:** the cutoff softmax over edges in several passes. The forward has a 139 us gather
  and a 114 us pointwise kernel; the backward has kernels of 105, 246 and 57 us. About 0.7 ms in water.
- **Edge-geometry and force/virial glue inside the package:** edge vectors and strain (71 + 72 us), spline indices
  (~130 us), and the backward assembly (100 + 164 us, a 310 us reduction, 146 us). About 1.0 ms in water.

Ranked next steps (all exact; each per-edge item scales with the edge count, so CsPbI3 gains about 1/5 of water's):
1. G-1, the cutoff filter as one Kokkos scan (pair style only; in progress).
2. G-2, the cutoff softmax inside the attention kernels (online softmax per receiver, forward and backward).
3. G-3, edge geometry and force/virial assembly inside the edge kernels.

### G-1 result: the cutoff filter as one Kokkos scan (2026-11-24)

Change (`lammps/pair_style/KOKKOS/pair_transformers_ace_aot_kokkos.{h,cpp}`): one `Kokkos::parallel_scan` over the
candidates computes the float32 squared distance, tests it against the margin and writes the kept (sender,
receiver) pairs, in order, into the model's edge buffer. It replaces 12 ATen kernels and the host sync of
`torch::nonzero`. `TRACE_AOT_TORCH_FILTER=1` restores the ATen path. The previous binary is kept as
`build-kk-aot/lmp.fix2-20261124` on pc38. Logs in `logs/t6f/`.

Pre-registered and measured (idle GPU in every run):
- **G1**: step-0 forces and energy of the new binary against the previous one, max abs dF <= 1e-5 eV/A. Water frame
  393: 1.9e-6 eV/A, |dE| 7.3e-7 eV for the cell. Rattled CsPbI3: 4.2e-7 eV/A, |dE| 1.0e-6 eV. **Pass** (atomic-add
  noise).
- **G2**: the section C end-to-end check, s52 packages, Kokkos. All 10 runs pass; worst max abs dF 7.1e-6 eV/A, |dE|
  1.0e-6 eV/atom, pressure 6.6e-6 relative. Unchanged. **Pass.**
- **G3**: water MD with Kokkos >= 4% faster, CsPbI3 not slower. ms per step, median of 3 interleaved repeats:

| system | previous | fused filter | change |
|---|---:|---:|---:|
| CsPbI3 10240 | 3.451 | **3.310** | -4.1% (-0.14 ms) |
| CsPbI3 20480 | 6.619 | **6.494** | -1.9% (-0.13 ms) |
| water 11664 | 9.466 | **8.975** | -5.2% (-0.49 ms) |

**Pass.** The 10k gain (0.14 ms) is larger than the filter's kernel time there (about 0.09 ms). The removed host
sync of `nonzero` is the likely reason; that has not been checked.

### G-2: the attention's cutoff softmax as fused kernels (2026-11-24/25)

Physics. alpha_e = c_e exp(l_e) / (1 + sum_k c_k exp(l_k)). The 1 is the null channel: with it, the attention update
and its first two radial derivatives vanish with the C2 envelope. It is evaluated with the exact shift m_i = max(0,
max l). `transformers_ace/fused_softmax.py` computes the same alpha:
- forward: three edge passes (segment max, segment sum, normalisation);
- backward: two passes with the exact derivatives, dL/dl = alpha (g - G_i) and dL/dc = exp(l - m)/S (g - G_i), with
  G_i = sum alpha g. The clamp of the denominator at 1e-12 is reproduced.
- Opt-in: `--fused-softmax`.

Tests (`tests/test_fused_softmax_gpu.py`, 9 passed on pc38):
- Pre-registered: alpha to 1e-6 and both gradients to 1e-5 relative (max-normalised), for receiver-sorted and
  shuffled edges, logits near 100, zero cutoff weights and receivers without edges; and the program and its package
  against the program without. Measured: alpha <= 6.6e-7, d/dl <= 1.3e-6, d/dc <= 7.9e-7.
- A stricter element-wise check added afterwards failed at first. Against the float64 truth (`softmax_vs_f64.py`), the
  current torch implementation's d/dl is off by 2-3e-2 element-wise (99.9th percentile: autograd through the max
  shift, cancelling terms in float32). The fused kernel's is off by 1.2-2.2e-5 (about 1000x better). Max-normalised
  errors are equal, about 1e-6.
- The test now requires the fused kernel to be no less accurate than the reference against float64. It passes.
- With logits near 100 a receiver with all cutoff weights zero hits the clamp, where d/dc reaches 1.7e12. Both
  implementations agree there.

Speed. Pre-registered: water Kokkos MD >= 3% faster than the s52 packages, CsPbI3 not slower.
- **G-2 (kernels at the default launch, BLOCK 64, 4 warps; `logs/t6s/t6s.log`): fails.** Water 8.964 -> 8.994 ms
  (+0.3%); CsPbI3 -0.5%.
  - A profile of the package showed the fused kernels in place, 14 fewer kernels per step. But `_sm_max`, `_sm_sum`
    and `_sm_bwd_g` took about 146 us each, against a memory floor of about 40 us.
  - The backward glue fell from 420 to 228 us, but the forward rose from 294 to about 400 us.
- **Launch sweep** (`tools/speed/bench_fused_softmax.py`; `logs/t6s/sweep_*.log`):
  - Water size: the five kernels take 268 us at (BLOCK 64, 1 warp) against 538 us at the default.
  - CsPbI3 size: bimodal (the same kernel at about 20 or about 65 us, clock states). (64, 1) sat at the 20 us floor.
- **G-2b (64, 1 for every kernel; `logs/t6s/t6t.log`), ms per MD step, median of 3 interleaved repeats, idle GPU:**

| system | style | s52 | s6t (G-2b) | change |
|---|---|---:|---:|---:|
| CsPbI3 10240 | Kokkos | 3.309 | 3.249 | -1.8% |
| CsPbI3 20480 | Kokkos | 6.495 | 6.377 | -1.8% |
| water 11664 | Kokkos | 8.979 | **8.738** | **-2.7%** |
| CsPbI3 10240 | CPU style | 4.025 | 3.948 | -1.9% |
| CsPbI3 20480 | CPU style | 7.833 | 7.752 | -1.0% |
| water 11664 | CPU style | 9.865 | 9.624 | -2.4% |

- Accuracy (check B against the exact float64 model): all 8 pass, unchanged (worst max abs dF 7.1e-6 eV/A, water).
  Against s52, forces differ by 2.8e-7 / 5.3e-7.
- **G-2b misses the water bar: 2.7% against 3%.** It is faster on every system and both styles, and its repeats agree
  within 0.2%. The gain is 0.24 ms per water step, against the 0.5 ms estimated from the profile. Whether to adopt it
  is the user's decision.

## H. Step 5.6: two GPUs on two machines with packages sized for one rank (2026-11-25)

The user asked for the two-GPU work once pc10's GPU was free ("start the 2 gpu work and make sure you perform every
test precisely"). The earlier attempt (`../benchmark_multigpu_timing/`) gave each rank the whole-system package and
so measured the padding, not the GPUs.

Set-up (`logs/t56/`):
- Both sides use the 5.2 packages (5.1 + 5.7 + 5.2; G-2b is not adopted) and the fused-filter Kokkos binary.
- 1 GPU: the whole-system packages `s52_*`.
- 2 ranks: per-rank packages `r52_*`, sized from the measured per-rank maxima (`../benchmark_multigpu_timing/logs/`)
  plus about 10%:

| system | max_local | max_atoms | max_edges | measured per rank (owned / ghosts) |
|---|---:|---:|---:|---|
| CsPbI3 10k | 5376 | 10752 | 107520 | 5121 / 4592 |
| CsPbI3 20k | 11264 | 18432 | 215040 | 10245 / 6708 |
| water | 6144 | 16896 | 600064 | 5841 / 9620 |

- Network: 1 Gb/s Ethernet on both machines (`eno1`, `enp5s0`). Kokkos without GPU-aware MPI, so ghost data goes
  GPU -> host -> TCP.
- Estimate before the runs: about 110 KB of ghost positions and as much in ghost forces per step at CsPbI3 10k,
  i.e. about 1.8 ms of communication, comparable to half the model's time.
- Every run checked both GPUs idle first (`apps10:[] apps38:[]` in every line of `run.log`).
- Rank placement in `where`.
- The first launch failed in Open MPI ("Too many open files" at pc10's default soft limit of 1024;
  `failed_ulimit_20261125/`). `ulimit -n 65536` in the script fixed it. Why the same command had worked on 2026-11-24
  is not known.

T1, correctness (pre-registered: |dE| <= 1e-4 eV, max abs dF <= 1e-5 eV/A, step 0, pc10 + pc38 with per-rank
packages against 1 GPU with the whole package). **Pass:**

| system | abs dE (whole cell) | max abs dF | max abs F |
|---|---:|---:|---:|
| CsPbI3 10k | 4.0e-6 eV | 4.5e-7 eV/A | 1.68 |
| CsPbI3 20k | 3.0e-6 eV | 5.8e-7 eV/A | 1.68 |
| water | 1.6e-5 eV | 1.9e-6 eV/A | 3.20 |

T2, timing (a measurement, no pass bar). LAMMPS Kokkos, ms per step, median of 3 interleaved repeats, and the LAMMPS
breakdown of the median run (avg / max over ranks):

| system | configuration | ms/step | vs 1 GPU | Pair | Comm |
|---|---|---:|---:|---:|---:|
| CsPbI3 10k | 1 GPU (pc38) | 3.309 | 1.00x | 3.21 | 0.05 |
| CsPbI3 10k | 1 GPU (pc10) | 3.215 | 1.03x | 3.14 | 0.03 |
| CsPbI3 10k | 2 ranks on one GPU | 4.949 | 0.67x | 3.89 / 4.03 | 0.74 / 0.89 |
| CsPbI3 10k | **pc10 + pc38** | **3.710** | **0.89x** | 1.90 / 1.95 | 1.54 / 1.57 |
| CsPbI3 20k | 1 GPU (pc38) | 6.486 | 1.00x | 6.37 | 0.05 |
| CsPbI3 20k | 1 GPU (pc10) | 6.390 | 1.02x | 6.30 | 0.04 |
| CsPbI3 20k | 2 ranks on one GPU | 8.382 | 0.77x | 7.41 | 0.65 |
| CsPbI3 20k | **pc10 + pc38** | **5.294** | **1.23x** | 3.44 / 3.49 | 1.58 / 1.61 |
| water | 1 GPU (pc38) | 9.054 | 1.00x | 8.97 | 0.04 |
| water | 1 GPU (pc10) | 8.856 | 1.02x | 8.80 | 0.02 |
| water | 2 ranks on one GPU | 11.411 | 0.79x | 10.94 | 0.31 |
| water | **pc10 + pc38** | **7.654** | **1.18x** | 4.96 / 5.03 | 2.52 / 2.53 |

Reading:
- **With rank-sized packages, two GPUs beat one on CsPbI3 20k (1.23x) and water (1.18x).** At CsPbI3 10k they lose
  (0.89x): the communication (1.54 ms) costs more than half the model saves.
- Model work per rank (Pair) is 0.59 of the one-GPU time at 10k (1.90 / 3.21), 0.54 at 20k and 0.55 for water.
  That matches the estimate of (owned + ghosts) / all, about 0.57, since the ghosts cost edges and rows.
- Comm is 1.5-1.6 ms at CsPbI3 10k and 20k and 2.5 ms in water. It grows with the ghost count (4600, 6700, 9500),
  about 0.2-0.3 ms per 1000 ghost atoms, consistent with 1 Gb/s for positions out and forces back (a reading, not a
  separate measurement of the link). Comm includes the wait for the slower rank. pc10's GPU is 2-3% faster than
  pc38's (P against A), so part of it is load imbalance.
- Two ranks on one GPU always lose (0.67-0.79x): the GPU is shared, and Pair per rank does not halve.
- The ceiling follows from the physics of the decomposition. Compute scales with each rank's volume, ghosts and
  communication with its surface. So two GPUs pay off more as systems grow, and less on this 1 Gb/s link than on a fast
  interconnect or with GPU-aware MPI (neither is available here).

## I. Multi-GPU at 50k atoms; the communication path found and tuned (2026-11-25)

The user asked for large systems first, then code and setting changes, as a researcher would ("try 50K atoms MD").
G-2b is adopted from here on: exact, more accurate in the backward, faster everywhere (the user: "you should be able
to decide and accept steps based on the most accurate and faster speed").

Systems:
- CsPbI3 `data.NVT` x 5x1x1: 51,200 atoms, 417 x 77 x 71 A, NVE from 400 K.
- Water x 5x5x5: 54,000 atoms, 80 x 81 x 80 A, frozen positions (force evaluation, as in the water timing).

Exact counts from the data files (`count50k.py`), for 1 domain and for 2 ranks splitting x:

| system | 1 GPU: owned / ghosts / edges | per rank: owned / ghosts / edges |
|---|---|---|
| CsPbI3 | 51,200 / 18,521 / 976,550 | 25,601 / 10,182 / 488,330 |
| water | 54,000 / 37,057 / 5,012,750 | 27,000 / 33,548 / 2,507,625 |

Packages (full flag set, including `--fused-softmax`), capacities from these counts + ~9%:
- whole system: CsPbI3 51200 / 75776 / 1,064,960; water 54000 / 98304 / 5,447,680 (local / atoms / edges);
- per rank: CsPbI3 27648 / 39936 / 532,480; water 28672 / 65536 / 2,738,176.
- All four exports pass their verification. GPU memory peaks at about 1.9 GB (water, one GPU).

One incident. The first launch hung for about 4 hours before any run (`logs/t50/hung_20261125/`). The memory sampler
started on pc38 over ssh kept the ssh session open (its stderr was inherited), so the script blocked. The 4 hung
processes (mine) were stopped by PID. The sampler is now fully detached, and a test showed the detached form returns
at once.

T1, correctness (step 0, pc10 + pc38 per-rank packages against 1 GPU; bars 1e-4 eV and 1e-5 eV/A). **Pass:**
- CsPbI3: |dE| 3.0e-5 eV (whole cell), max abs dF 4.8e-7 eV/A.
- water: |dE| 2.4e-5 eV, max abs dF 1.9e-6 eV/A.

T2, timing (LAMMPS Kokkos, median of 3 interleaved repeats; both GPUs idle in every run; every run exit 0 with 0
dangerous builds):

| system | 1 GPU (pc38) | 1 GPU (pc10) | pc10 + pc38 | speed-up | Pair per rank (avg/max) | Comm |
|---|---:|---:|---:|---:|---:|---:|
| CsPbI3 51,200 | 17.162 ms | 16.955 | 10.870 | 1.58x | 8.48 / 8.57 | 1.96 |
| water 54,000 | 44.134 | 43.852 | 29.525 | 1.49x | 22.08 / 22.20 | 7.23 |

- Model work per rank is now exactly half the one-GPU time (8.48 / 16.98, 22.08 / 44.04). Ghosts no longer cost
  model time at this size.
- Load imbalance is 0.1 ms.
- Communication is the limit in water.

Where the communication time goes (each a test that could have refuted the reading before it):
1. **Not our pair style.** The same boxes, decomposition and 7 A ghost shell, with a pair style that computes nothing
   (`lj/cut/kk`, epsilon 0; `in.zero`, `zero.log`), give Comm 1.62 ms (CsPbI3) and **9.09 ms (water)**, with 2 ranks
   over the network. On 1 GPU the same exchange is a local copy: 0.18 and 0.95 ms. With TRACE, water's Comm was lower
   (7.23 ms), so part of the exchange overlaps the model.
2. **The link.** Raw TCP pc10 -> pc38: 500 MB in 5.47 s = 731 Mb/s (nc). Water exchanges about 9.4k x-face ghosts
   (positions out, forces back, 24 bytes each), 4 messages of about 113 KB per step. The bound at 91 MB/s is about
   5.0 ms; 9.1 ms was measured.
3. **Open MPI's TCP protocol.** Sweep on the communication-only water case (`mca.log`; Comm per step, 3 repeats):

| Open MPI setting | Comm (ms per step) |
|---|---|
| M0: defaults (64 KB eager limit, 128 KB max send) | 9.19 / 9.21 / 9.09 |
| M1: 4 MB socket buffers | 9.38 / 9.62 / 9.25 |
| **M2: M1 + eager limit, rendezvous eager limit and max send size 512 KB** | **5.90 / 5.84 / 5.84** |
| M3: M2 + 2 TCP links | 5.89 / 5.86 / 5.94 |

The 113 KB halo messages were above the 64 KB eager limit, so each went through the rendezvous protocol (an extra
round trip) in 128 KB fragments. M2 sends each in one piece and lands near the 5.0 ms bound.

4. **TRACE with M2** (`m2.log`; interleaved with the defaults, 3 repeats):

| system | defaults | M2 | speed-up vs 1 GPU |
|---|---:|---:|---:|
| CsPbI3 51,200 | 10.881 ms (Comm 2.00) | 10.861 ms (Comm 1.95) | 1.58x |
| water 54,000 | 29.557 ms (Comm 7.24) | **27.873 ms (Comm 5.56)** | 1.49x -> **1.58x** |

- Step-0 check with M2 (water): |dE| 2.5e-5 eV and max abs dF 2.3e-6 eV/A against 1 GPU, unchanged.
- CsPbI3 is unchanged, as predicted: its x-face messages (about 1.7k atoms x 24 bytes, ~41 KB) were below the eager
  limit already.
- **Adopted for multi-node runs:** `--mca btl_tcp_sndbuf 4194304 --mca btl_tcp_rcvbuf 4194304 --mca
  btl_tcp_eager_limit 524288 --mca btl_tcp_rndv_eager_limit 524288 --mca btl_tcp_max_send_size 524288`. It is a
  transport setting and cannot change the physics.

What is left (water, 2 GPUs): Comm 5.6 ms of 27.9, against a bound of about 5.0 ms at the measured link speed. With
the current halo, the remaining options are:
- send fewer bytes (e.g. a thinner skin: ghost cutoff 7 -> 6.5 A, about 7% fewer, against more frequent rebuilds);
- hide the exchange behind computation (split each step's model call into interior receivers, which need no ghosts,
  and boundary receivers, computed once the ghosts arrive);
- faster hardware (GPU-aware MPI or a faster link; not available on these machines).

## J. Energy conservation on two GPUs at 50k atoms (2026-11-25)

The one multi-GPU correctness test still missing: a long NVE run across the two machines, so that atom migration
between ranks and neighbour rebuilds across the boundary are exercised.

Set-up (`logs/t50nve/`):
- 1 GPU (pc38, whole-system package) against pc10 + pc38 (per-rank packages, Open MPI M2 transport).
- Same inputs (the `benchmark_conservation` NVE inputs with `replicate 5 1 1` / `5 5 5`), same seed and the same
  starting velocities (`velocity create`, loop all).
- CsPbI3 51,200 atoms: 400 K, 2 fs, 10 ps. Water 54,000 atoms: 300 K, 0.5 fs, 10 ps.
- Scored with `../benchmark_conservation/analyse_nve.py`, the first 1 ps discarded.

Pre-registered:
- N1: stability (complete, 0 dangerous builds, no lost atoms, no capacity overflow);
- N2: 2-GPU fluctuation within 20% of 1-GPU;
- N3: drifts agree within 2 combined SE (one repeat of each if N3 failed, decided in advance; not needed).

| system | configuration | drift +- SE (micro-eV/atom/ns) | fluctuation (micro-eV/atom) | ms per MD step |
|---|---|---:|---:|---:|
| CsPbI3 51,200 | 1 GPU | -2.01 +- 1.30 | 0.0491 | 17.39 |
| CsPbI3 51,200 | pc10 + pc38 | -1.83 +- 1.30 | 0.0491 | 10.97 (1.59x) |
| water 54,000 | 1 GPU | +445.7 +- 23.7 | 1.452 | 45.26 |
| water 54,000 | pc10 + pc38 | +457.8 +- 19.8 | 1.344 | 29.09 (1.56x) |

- **N1 pass** (all four runs: exit 0, 0 dangerous builds, no lost atoms).
- **N2 pass** (fluctuation ratios 1.000 and 0.925).
- **N3 pass** (drift differences 0.19 and 12.1 against 2 SE of 3.7 and 61.8).

The identical CsPbI3 fluctuation was checked rather than accepted, by comparing the two trajectories over time:
- The runs differ from step 0 (dPE 2e-10 eV/atom).
- In the crystal the difference grows about 10x per ps: temperature differs by 8.9e-7 K at 1 ps, 1.0e-4 K at 5 ps
  and 1.1e-2 K at 10 ps. The two trajectories stay nearly identical over 10 ps.
- Water (a liquid) decorrelates within about 1 ps: 0.19 K at 1 ps, 1.15 K at 10 ps.
- The logs confirm 1 and 2 processes.

Water's drift at 0.5 fs, +446 to +458 micro-eV/atom/ns, is resolved here (SE about 20, 901 samples). It lies within
the run-to-run spread found at 11,664 atoms (+187 to +568; section D).

Multi-GPU status after this section:
- correctness at step 0 (sections H, I) and over 10 ps of NVE (this section) on two machines;
- 1.56-1.59x on two GPUs at 50k atoms in real MD;
- the communication path tuned to about 10% above the measured link bound.

Not done: overlapping communication with computation, and systems beyond 50k atoms.

## K. Multi-GPU: Kokkos communication options and load balance, measured, no gain (2026-11-25)

TRACE on 2 GPUs (pc10 + pc38), 50k atoms, Open MPI M2 transport; interleaved, 3 repeats each (`logs/t50kb/`).

(1) Kokkos packing on the device (`comm device`, the default) against the host (`comm host`). Run without the
balance command (`k.log`), ms per step:

| system | comm device | comm host | change |
|---|---:|---:|---:|
| CsPbI3 51,200 | 10.83 (10.80, 10.83, 10.86) | 10.94 (10.93, 10.94, 10.94) | +1.0% |
| water 54,000 | 27.85 (27.87, 27.85, 27.85) | 27.88 (27.78, 28.06, 27.88) | +0.1% (noise) |

The default stays. GPU-aware MPI is off, as LAMMPS detects (`Turning off GPU-aware MPI since it is not detected`).

(4) Load balance (`kb.log`).
- pc10's GPU is 0.6-1.2% faster than pc38's (section I, single-GPU runs). So the x cut was moved towards rank 0
  (pc10): 0.503 and 0.510 for CsPbI3.
- Water failed: LAMMPS puts its cubic box on a 1 x 2 x 1 grid, so an x cut does not exist ("Unknown balance keyword
  0.5"). Not repeated, given the CsPbI3 result below.
- CsPbI3 with the cut moved: 12.10 and 12.09 ms against 12.17 ms for the same input at cut 0.5 (-0.6%), as expected
  from the imbalance.
- **But the balance command itself costs about 1.3 ms per step.** With an unchanged cut (imbalance 1.00004),
  Neigh rose from 0.0026 s to 0.135 s per 100 steps, for the same 3 neighbour builds (about 45 ms per build against
  about 0.9 ms). All balanced runs are therefore slower than the 10.86 ms without the command.
- Hypothesis, not checked in the LAMMPS source: the non-uniform layout `balance` sets sends neighbour building to a
  slower path.
- **Dropped:** the method costs more than ten times the imbalance it corrects.

Remaining multi-GPU ideas: float32 reverse communication of the ghost forces (exact; about 1.4 ms per water step
expected), and hiding the halo exchange behind the interior computation (largest, most invasive).

## L. Multi-GPU: ghost forces returned as float32 (2026-11-25), adopted for multi-GPU runs

The idea. The package returns forces in float32, so every ghost force LAMMPS sends back to its owner is a float32
number, sent as 3 doubles (24 bytes). With `newton off` LAMMPS sends nothing back, and the pair style returns the
ghost forces itself: 3 float32 per ghost, packed into 1.5 doubles (12 bytes).
- First-hop values are sent bit-exactly.
- A corner ghost that received contributions in a later swap carries their double sum, rounded once to float32
  (<= 0.5 ulp, ~6e-8 relative). That is about 16x below the package's own float32 error against float64.
- Code: `lammps/pair_style/KOKKOS/pair_transformers_ace_aot_kokkos.{h,cpp}`. `newton on` (the default) is unchanged.
- The previous binary is kept as `lmp.g1-20261125`.

Bugs found on the way, each by measurement (`logs/f32/`):
1. **First build: all ghost forces lost on 2 ranks.** max abs dF 0.84 eV/A (CsPbI3), 1.34 (water); 1 rank correct.
   - The error sat on every atom that receives ghost contributions, near any face (x, y, z), and on no interior atom
     (0 of 31,191). Identical on 2 ranks on one GPU and on two machines (4.8e-7 apart), so not the network.
   - Debug prints (`TRACE_AOT_DEBUG_REVERSE=1`): on 2 ranks the device pack and unpack were never called.
     `reverse_pair_comm_legacy = 1` and `gpu_aware = 0`, against 0 and 1 on 1 rank (`out.D1`, `out.D2`).
   - `KOKKOS/kokkos.cpp`: with more than one rank and no GPU-aware MPI, LAMMPS turns "comm device" into "comm no".
     All communication (atom, pair, fix, compute) then takes the host path, which calls the pair's host
     `pack_reverse_comm`. That was not implemented, so the base version sent nothing.
   - The job was stopped (by PID) before its MD stage.
2. **Second build: Kokkos abort** ("Concurrent modification of host and device views in DualView atom:f"). After
   compute(), VerletKokkos marks the pair's `datamask_modify` modified on the device, while the host copy was marked
   newer. Fix: sync the forces back to the device right after the host exchange. LAMMPS's own legacy force return
   makes the same copies.
- A consequence for all multi-GPU runs here: every halo exchange already goes through host arrays (no GPU-aware MPI).
  That is part of why the bare exchange cost more than the link bound (section I).

Tests on the final build:
- **R1** (step 0; bar max abs dF <= 1e-5 eV/A against 1 GPU). Pass:
  - CsPbI3: 5.4e-7 (2 ranks on one GPU) and 6.0e-7 (pc10 + pc38) eV/A, against 4.8e-7 for the newton-on 2-GPU path.
  - water: 2.4e-6 and 2.1e-6, against 1.9e-6.
  - |dE| <= 5.6e-5 eV. The net force is the same as with 1 GPU.
- **R3** (2 GPUs, interleaved with newton on, 3 repeats; ms per step):

| system | newton on | float32 return | change |
|---|---:|---:|---:|
| CsPbI3 51,200 | 10.821 (Comm 1.92, Pair 8.49) | **10.650** (Comm 0.95, Pair 9.46) | -1.6% |
| water 54,000 | 27.829 (Comm 5.56, Pair 22.07) | **26.929** (Comm 2.57, Pair 24.10) | -3.2% |

  - Comm is halved; only the forward exchange is left in it.
  - Pair now contains the force return and the host round trip of the force array (about +1-2 ms).
  - Net saving: 0.9 ms per water step, against the 1.4 ms estimated.
- **R2** (10 ps NVE on 2 GPUs against the 1-GPU runs of section J; drift +- SE in micro-eV/atom/ns, fluctuation in
  micro-eV/atom):

| system | 1 GPU | 2 GPUs, float32 return | N2 fluct ratio | N3 |
|---|---|---|---:|---|
| CsPbI3 | -2.01 +- 1.30, 0.0491 | -1.96 +- 1.29, 0.0491 | 1.000 | 0.05 vs 2 SE 3.66: pass |
| water | +445.7 +- 23.7, 1.452 | +387.9 +- 21.7, 1.359 | 0.936 | 57.9 vs 2 SE 64.2: pass |

  N1 passes too: stable, 0 dangerous builds, no lost atoms.

**Adopted for multi-GPU runs** (`newton off` in the input, `-pk kokkos newton off`). One-GPU runs keep `newton on`:
newton off on one rank uses the device path, and its timing was not measured.

Two GPUs against one at 50k atoms, now: CsPbI3 17.16 -> 10.65 ms (1.61x), water 44.13 -> 26.93 ms (1.64x).

## M. The remaining multi-GPU tests: pressure tensor, small sizes, NPT (2026-11-26)

The user asked whether every multi-GPU test had been done. Three were missing: the virial / pressure on 2 GPUs
(the step-0 checks had compared energy and forces only, and newton off changes the virial bookkeeping), the float32
force return below 50k atoms, and a pressure-coupled run. Logs in `logs/t60/`; Open MPI M2 transport throughout.

**V1, step 0** (`in.v`). Energy, forces and the full pressure tensor against 1 GPU with newton on. Configurations:
2 GPUs with newton on (LAMMPS's force return), 2 GPUs with newton off (float32 return), and 1 GPU with newton off
(50k only). Bars: each pressure component within 1e-5 x max|P|, max abs dF <= 1e-5 eV/A, |dE| <= 1e-4 eV.
**All 12 comparisons pass.**

| system | configuration | max abs dP / max abs P | max abs dF (eV/A) | abs dE (eV) |
|---|---|---:|---:|---:|
| CsPbI3 51,200 | 2 GPU newton on / float32 return / 1 GPU newton off | 5.1e-8 / 2.6e-8 / 2.4e-9 | 4.7e-7 / 5.0e-7 / 5.1e-7 | 4.4e-6 / 9.2e-6 / 2.8e-6 |
| water 54,000 | same | 3.8e-7 / 3.5e-7 / 5.8e-8 | 1.9e-6 / 2.1e-6 / 2.2e-6 | 3.0e-5 / 8.9e-6 / 7.9e-6 |
| CsPbI3 10,240 | 2 GPU newton on / float32 return | 6.4e-8 / 6.4e-8 | 4.8e-7 / 5.4e-7 | 6.0e-7 / 1.4e-6 |
| CsPbI3 20,480 | same | 3.2e-8 / 1.3e-7 | 4.9e-7 / 4.8e-7 | 1.8e-5 / 5.0e-6 |
| water 11,664 | same | 2.0e-7 / 2.0e-7 | 2.4e-6 / 1.7e-6 | 1.6e-5 / 5.9e-6 |

**T-small**: float32 return against LAMMPS's own force return, 2 GPUs, rank packages `r52_*` (section H), median of 3
interleaved repeats, ms per step:

| system | newton on | float32 return | change | vs 1 GPU (section H) |
|---|---:|---:|---:|---:|
| CsPbI3 10,240 | 3.706 | **3.530** | -4.8% | 0.94x |
| CsPbI3 20,480 | 5.298 | **5.104** | -3.7% | 1.27x |
| water 11,664 | 7.656 | **7.331** | -4.3% | 1.24x |

The float32 return helps at every size. At 10k atoms two GPUs are still slightly slower than one.

**NPT** (`in.npt`; Nose-Hoover, isotropic, 1 bar; CsPbI3 400 K, 2 fs, 2500 steps; water 300 K, 0.5 fs, 10,000
steps; 5 ps each). 2 GPUs (float32 return) against 1 GPU (newton on), same seed.
- Bars, before the runs: CsPbI3, |dV|/V <= 1e-5 at 1 ps (the crystal's trajectories stay close, section J); both
  systems, last-half means of V, P, PE and T within 3 combined block SE.

| system | dV/V at 0.2 / 1 / 2 / 5 ps | last-half means (1 GPU vs 2 GPU) | speed |
|---|---|---|---|
| CsPbI3 | 4.2e-12 / **1.7e-11** / 1.1e-10 / 4.2e-10 | V 2384094.387 vs .388 A^3 (3 SE 1244); P -2.06 vs -2.06 bar; PE and T equal to the printed digits | 17.41 -> 11.17 ms (1.56x) |
| water | 3.1e-10 / 1.0e-5 / 1.4e-3 / 3.6e-3 (decorrelated, a liquid) | V 517487 vs 517418 (3 SE 606); P -1.7 vs -21.2 bar (3 SE 129); PE -7052.2 vs -7049.1 eV (3 SE 8.7); T 300.02 vs 300.00 K | 45.40 -> 28.51 ms (1.59x) |

- **Pass.** The CsPbI3 box started at 6005 bar and expanded by 5% to about 0 bar. The 2-GPU run follows the 1-GPU
  trajectory to 1.7e-11 in volume at 1 ps, so the virial on two GPUs drives the barostat correctly.
- The runs are distinct computations: temperature differs by 3.4e-8 K at 0.2 ps, growing with time.
- The per-rank capacities held through the expansion: 0 dangerous builds in all four runs.

Multi-GPU status after this section, all on pc10 + pc38:
- step-0 energy, forces and pressure tensor at 10k-54k atoms;
- 10 ps NVE and 5 ps NPT at 50k atoms, both force-return paths (NVE) and the float32 path (NPT).

Not done:
- a direct single comparison of 2 GPUs against the float64 training model (it holds only by transitivity: 2 GPUs =
  1 GPU at float32 round-off, and 1 GPU = the float64 model, section C);
- longer runs and other seeds;
- more than 2 GPUs (not available).

## N. Multi-GPU: longer NVE runs with three new seeds (2026-11-27)

The user asked for the longer multi-GPU runs with other seeds (section M, "Not done"). Logs in `logs/t70/`
(`t70.sh`, `in.nve`). Packages and binary are those of sections J and M (`t50/w50_*`, `t50/r50_*`).

Set-up, written before the runs:
- 1 GPU (pc38, whole-system package, newton on) against 2 GPUs (pc10 + pc38, per-rank packages, float32 force
  return, newton off; Open MPI M2 transport).
- Velocity seeds 7, 2027 and 31415 (section J used 1428); the same seed for both configurations.
- CsPbI3 51,200 atoms: 400 K, 2 fs, 25,000 steps = 50 ps (5x section J). Water 54,000 atoms: 300 K, 0.5 fs,
  50,000 steps = 25 ps (2.5x section J).
- Scored with the estimator of `../benchmark_conservation/analyse_nve.py` (OLS drift, SE inflated by the block
  statistical inefficiency), the first 1 ps discarded.
- Before each run the script waits until neither GPU has a compute process.

Pre-registered bars:
- N1: stability, all 12 runs (exit 0, 0 dangerous builds, no lost atoms).
- N2: per seed, 2-GPU fluctuation within 20% of 1-GPU.
- N3: per seed, the drifts of the two configurations agree within 2 combined SE. Six comparisons are made, so one
  failure at 2 SE that lies within 3 SE is expected by chance at about 25% and is reported, not counted as a defect;
  a failure beyond 3 SE, or two failures, fails N3.
- N4: over the three seeds, the mean drift of 2 GPUs and of 1 GPU agree within 2 SE of their difference, the SE taken
  from the seed-to-seed scatter of the paired differences.
- N5 (speed, reported, no bar): ms per step of each run.

Run history: pc10 shut down for a reboot at about 09:00 GMT during the two-GPU water run of seed 2027. That run, and
the one-GPU CsPbI3 run of seed 31415 that pc10's script had launched on pc38, were cut (at steps ~13,000 of 50,000 and
11,320 of 25,000). Their partial logs are kept as `*.interrupted` and are not scored. After the reboot both runs were
repeated from the start with identical settings, together with the rest of the queue (`t70_resume.sh`,
`t70_resume.log`). The script waited about 30 minutes once for another user's GPU jobs on both machines.

Results (`score_t70.py`, exit 0):

| system | seed | drift +- SE, 1 GPU (micro-eV/atom/ns) | drift +- SE, 2 GPUs | difference / combined SE | fluctuation 1 GPU / 2 GPUs (micro-eV/atom) | ms per step 1 GPU / 2 GPUs |
|---|---:|---:|---:|---:|---:|---:|
| CsPbI3 51,200, 50 ps | 7 | -0.65 +- 0.11 | -0.70 +- 0.08 | -0.36 | 0.0323 / 0.0329 | 17.39 / 10.84 (1.60x) |
| | 2027 | -0.66 +- 0.09 | -0.72 +- 0.11 | -0.42 | 0.0328 / 0.0332 | 17.39 / 10.87 (1.60x) |
| | 31415 | -0.85 +- 0.07 | -0.84 +- 0.09 | +0.08 | 0.0334 / 0.0334 | 17.41 / 10.89 (1.60x) |
| water 54,000, 25 ps | 7 | +295.2 +- 13.4 | +308.2 +- 13.4 | +0.68 | 1.355 / 1.379 | 45.25 / 28.12 (1.61x) |
| | 2027 | +285.1 +- 13.5 | +296.0 +- 9.2 | +0.67 | 1.371 / 1.342 | 45.30 / 28.05 (1.61x) |
| | 31415 | +317.3 +- 18.0 | +307.8 +- 14.1 | -0.42 | 1.399 / 1.376 | 45.27 / 28.06 (1.61x) |

- **N1 pass.** All 12 runs complete, 0 dangerous builds, no lost atoms.
- **N2 pass.** Fluctuation ratios 0.979 to 1.017.
- **N3 pass.** No difference beyond 2 SE (largest 0.68 SE).
- **N4 pass.**
  - CsPbI3: mean paired difference -0.03 +- 0.02. This is 1.5 SE of a three-sample scatter, below the 2 SE bar,
    and 4% of the drift itself.
  - Water: +4.8 +- 7.2.

What the longer runs add to section J:
- CsPbI3's drift is resolved to about 0.1 micro-eV/atom/ns at 50 ps: -0.65 to -0.85 for three seeds on either
  configuration. It lies within the -2.0 +- 1.3 of section J's 10 ps run.
- Water's drift at 0.5 fs is +285 to +317 for the three new seeds. That is below section J's +446 to +458 (seed
  1428, 10 ps) and inside the +187 to +568 range found at 11,664 atoms (section D). The seed-to-seed spread exceeds the
  per-run SE, so a water drift should be quoted over seeds, not from one run.
- Mean temperatures: CsPbI3 403.7 K and water 264.2 K, the same on both configurations. Water's velocities were
  created at 300 K; why it settles at 264 K in NVE was not examined here, since it does not affect the comparison.
- The CsPbI3 trajectories stay close for longer than section J measured: |dT| 1e-7 K at 1 ps, 1e-4 K at 10 ps,
  about 1 K at 25 to 50 ps. The water trajectories decorrelate within 1 to 5 ps, as in section J.
- Speed is reproducible to 0.2% across seeds: 1.60x for CsPbI3 and 1.61x for water on two GPUs.

Multi-GPU status after this section:
- Done: energy conservation over 50 ps (CsPbI3) and 25 ps (water) for three seeds at 50k atoms, on the float32
  return path. Together with sections J and M, energy, forces, pressure, NVE and NPT agree with 1 GPU.
- Not done: a direct comparison of 2 GPUs against the float64 training model (it holds by transitivity), and more
  than 2 GPUs (not available).

## O. Multi-GPU: two GPUs against the float64 training model, directly (2026-11-27)

The last multi-GPU check not yet made directly. Until now "2 GPUs = the float64 model" held only by transitivity:
2 GPUs = 1 GPU (sections H, I, M) and 1 GPU = the float64 model (sections C, D).

Set-up, written before the runs:
- References: the float64 `TransformersACECalculator` results of sections C and D, unchanged (`e2e_*/<case>.ref.npz`
  on pc38). Ten structures:
  - CsPbI3 640 atoms (`data.CPI`), as is and rattled by 0.1 A;
  - the six water frames;
  - the 12- and 3-atom clusters translated by (150, 150, 150) A.
- LAMMPS `run 0` on pc10 + pc38 (2 MPI ranks, Kokkos style), Open MPI M2 transport.
- Four configurations:
  - rank packages `t50/r50_*` (those of sections J, M, N) and `t56/r52_*` (section H);
  - each with newton on (LAMMPS's force return) and newton off (float32 return).
- The input is `in.e2e` of section C with `newton ${nw}`. Scored with `tools/speed/lammps_end_to_end.py score`.
- Pre-registered bars, those of section C: |dE| <= 1e-5 eV/atom, max |dF| <= 1e-4 eV/A, pressure <= 1e-5 relative.
- Also reported (no bar): the worst values against section D's 1-GPU results (F1 water 7.37e-6, F2 CsPbI3 1.40e-6,
  F3 clusters 4.26e-6 eV/A).
- The two clusters sit in large boxes, so with two ranks one subdomain may hold no atom. A rank with no local atom is
  a case the pair style has not been tested on. A crash there is reported as a defect, not excluded.

Result: **all 40 runs pass** (`logs/e2e_mg/score.log`; scripts `e2e_mg.sh`, `in.e2e2`). Every run used 2 processes.

| structure | worst over the 4 configurations: abs dE (eV/atom) / max abs dF (eV/A) / pressure (rel) | 1 GPU, section D: max abs dF |
|---|---|---:|
| CsPbI3 640 | 1.02e-6 / 8.4e-7 / 5.8e-6 | |
| CsPbI3 640 rattled | 9.7e-7 / 1.54e-6 / 1.4e-6 | 1.40e-6 (F2, worst of both) |
| water, 6 frames | 1.3e-7 / 7.63e-6 / 6.6e-6 | 7.37e-6 (F1) |
| clusters translated by 150 A | 1.3e-7 / 4.13e-6 / 1.2e-6 | 4.26e-6 (F3) |

- **The 2-GPU results agree with the float64 training model as closely as 1 GPU does.**
  - The worst force is 7.6e-6 eV/A on two GPUs against 7.4e-6 on one, both about 1e-6 of max |F|.
  - The bar was 1e-4.
- The two force-return paths (newton on, float32 return) and the two rank-package families agree to round-off.
- The domains were split in every case (rank `Nlocal` min / max): CsPbI3 320 / 320, water 1536 atoms 654 / 882.
- The translated clusters ran with one rank holding no local atom (`Nlocal` min 0). The pair style handles an empty
  rank correctly, and the defect anticipated in the pre-registration did not occur.
  - **Correction (2026-11-27, section P):** that empty rank held no ghost atoms either (`Nghost` 0 on both ranks), so
    this run did not test the case. With `newton off` and an empty rank that holds ghosts, the Kokkos style hung
    (measured in section P) and is fixed there. The claim above holds only for an empty rank without ghosts.

Multi-GPU status after this section:
- Two GPUs now agree directly with the float64 training model in energy, forces and pressure, including with an
  empty rank.
- They agree with 1 GPU at step 0, over 10-50 ps of NVE for four seeds, and over 5 ps of NPT.
- Not done: more than 2 GPUs (not available).

## P. Code review of the branch and its fixes, each test-first (2026-11-27)

A review of the whole branch (3a4d282..a2578a5; the two pair styles, the deploy wrapper and the export rewrites read in
full, the generated-CG code in part, tools/ and tests/ not reviewed) reported six defects and three minor points.
Every fix was preceded by a test that failed on the unfixed code for the stated reason; the C++ fixes were deployed one at a
time (3, then 1, then 2), each rebuilt and re-tested. The LAMMPS builds gained the MC and MANYBODY packages for the
tests (`lmp.a2578a5` kept beside each binary).

| # | defect | failing test (measured on the unfixed code) | after the fix |
|---|---|---|---|
| 1 | Kokkos, `newton off`: a rank with no local atoms but with ghosts skipped the float32 reverse communication | 2 ranks, water cluster owned by rank 1, rank 0 ghosts only: hung, aborted by `mpirun --timeout 120` | energy and forces equal 1 rank; the empty rank's debug line shows nlocal 0, nall > 0 |
| 2 | both styles: species re-sent only on a list rebuild | `fix sgcmc` at 1e9 K (all flips accepted, list 5 steps old): last trial energy -19919.455 eV (the unflipped one) against a fresh evaluation of the final configuration of -19806.18 (kk) / -19669.43 eV (cpu) | equal to the fresh evaluation within 8 eps32 abs(E) |
| 3 | Kokkos: a second `pair_coeff` kept the first type -> Z table | energy after re-coeff -4302.71 eV against a fresh run's -2627.55 eV | equal within 8 eps32 abs(E) |
| 4 | export: a type map repeating an element (`O O H`) was refused by the species fold | ValueError "distinct atomic numbers" | the fold is over distinct species; equal to the unfolded program to 1e-12 |
| 5 | export: the default shared the radial basis unconditionally, refusing `radial_trainable` models | ValueError, also for an unperturbed trainable model (requires_grad test) | `share_radial_basis="auto"`: shared only where equal by value; a test also fails if an identical basis is not shared |
| 6 | `--fused-softmax` alone: the force program used torch.func, which refuses its custom backward | GPU, pc38: RuntimeError (setup_context) | blocks with Triton ops are marked `uses_triton`; program and package match |
| 7 | generated kernel sources written in place in the shared cache | the published file was opened for writing | one temporary file, then `os.replace` |
| 8 | the filter margin's extent ignored the triclinic tilt | none possible: the old margin was still a superset (factor 2.3 over the bound) | bounding box used for triclinic cells |
| 9 | two stale comments in the Kokkos header | - | corrected |

Corrections to the review itself, found by the failing-test step:
- The review named `fix atom/swap` as the trigger of defect 2. It is not: in this LAMMPS it rebuilds the list (exchange,
  borders, build) at the start of every swap round, so `ago == 0` at each trial and the species were refreshed anyway.
  Its test (composition kept, Cs <-> Pb at 1 K, none accepted) passed on the unfixed styles and is kept as a guard.
  The real trigger is `fix sgcmc` (post_force, no rebuild).
- A first sgcmc test counted acceptances at 1 K expecting none. sgcmc changes the composition, so with Delta mu = 0
  flips can be downhill; it was replaced by the ground-truth energy check above. Per-call energies come from a new
  opt-in debug line, `TRACE_AOT_DEBUG_ENERGY=1`.
- One energy bar (1e-9 relative) was a round number; it failed by run-to-run float32 atomics (1.1e-9). Bars are now
  8 eps32 abs(E), derived from float32 per-atom energies.

Checks after all fixes (final sources):
- Mac suite: 2238 passed, 64 skipped, 2 xfailed (2232 / 55 / 2 at a2578a5; +6 new tests, +9 GPU or LAMMPS tests
  skipped there).
- GPU tests on pc38: 40 passed (39 at a2578a5, plus the fused softmax alone).
- LAMMPS regressions (`tests/test_lammps_pair_regressions.py`, pc38): 8 passed.
- Speed, 3 interleaved repeats, idle GPU, `Loop time` (s), a2578a5 -> fixed: CsPbI3 10k kk 0.7526 -> 0.7528,
  cpu 0.8292 -> 0.8331; water kk 2.1559 -> 2.1538, cpu 2.2987 -> 2.2944. No change beyond the run-to-run spread.
- Section O repeated on pc10 + pc38 with the fixed binaries (tags `fx_`, 40 runs, all pass; `logs/e2e_mg/score_fixed.log`): worst max abs dF 7.4e-6
  eV/A (section O 7.6e-6), pressure 6.8e-6 (6.6e-6), energies equal to the printed digits.
- Scripts and logs: `logs/review_fixes/` (test runner, speed check, the two package rebuilds).
- Short NVE on 2 GPUs with the fixed binaries (newton off, float32 return, seed 7), against section N's same-seed
  run over the same steps (`logs/t71/`, `score_t71.py`; bars pre-registered there). CsPbI3 51,200, 5 ps: step-0
  energies bit-identical, detrended TotEng fluctuation ratio 1.001; water 54,000, 2.5 ps: step-0 TotEng +2.5e-5 eV
  (bar 5.3e-3), ratio 1.113; both complete, 0 dangerous builds, no lost atoms; the first 20 thermo rows agree to
  0.001 ueV/atom. All pass. (Per-step time 11.1 / 28.5 ms against 10.9 / 28.1 ms in section N's 50 ps runs; not an
  interleaved comparison, and the interleaved single-GPU check above shows no change.)
