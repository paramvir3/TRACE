# LAMMPS MD benchmark of `pair_style transformers_ace/aot`: before and after T1-T6 (2026-11-19)

- Machine: tcm-pc10, NVIDIA GeForce RTX 5060 Ti 16 GB, driver 615.71.09, torch 2.11.0+cu128, single GPU, no MPI.
- LAMMPS 30 Sep 2026 (stable, `lammps_version.txt`), built in `/home/bp443/pa483/lammps-trace/build-aot` with both
  TRACE pair styles from this branch (`-DBUILD_MPI=off -DBUILD_OMP=on`, CUDA arch 120).
- Model: `training/h100_run/model_h100.pt` (CsPbI3, r_max 6 A). System: `data.NVT` (10,240 atoms) and its 2x1x1
  replica (20,480), `in.scale` from `tests/run_lammps/benchmark_aot`: NVE, 400 K, 2 fs, 30 warm-up steps, then 100 timed.
- old = exported from `origin/main` (commit 3a4d282, before T1-T6); new = this branch with T1, T2, T3, T5 and T6
  (`--max-local` = number of local atoms). Same capacities for both: 18,432 rows / 217,088 edges (10k), 32,768 / 425,984 (20k).

| atoms | old ms/step | new ms/step | speed-up | new us/atom-step | new M steps/day |
|---:|---:|---:|---:|---:|---:|
| 10,240 | 90.92 | 20.27 | 4.49x | 1.98 | 4.26 |
| 20,480 | 172.60 | 39.86 | 4.33x | 1.95 | 2.17 |

Loop time of the 100 timed steps; Pair is 98.7 % (new) and 99.7 % (old) of it.

Checks:
- Export verification against eager passes for all four packages (forces <= 4.3e-6 eV/A, virial <= 1.0e-5 eV).
- Same trajectory: temperature identical to six figures at steps 0, 50 and 100; potential energy differs by a constant
  0.03-0.07 eV (~1e-7 relative; float32 summation order).
- NVE drift over 100 steps (new): 0.01 eV of 325,917 eV (10k), 0.04 eV of 651,835 eV (20k).
- The T6 guard: the 10k package on the 20k system stops with "TRACE/AOT: 20480 local atoms exceeds the compiled local
  capacity of 10240. Re-export with a larger --max-local." (`out.guard_check`).
