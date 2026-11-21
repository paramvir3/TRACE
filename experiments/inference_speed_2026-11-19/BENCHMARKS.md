# TRACE in LAMMPS: precision, energy conservation and speed (2026-11-21/22)

One write-up of the four benchmark steps agreed on 2026-11-21. Every number below is measured; each section names the
directory that holds its logs, scripts and pass criteria, which were written down before the runs.

## Summary

| what | result |
|---|---|
| Total energy | summed in float64; error of a 6.5e5 eV total 2.7e-9 eV (was 6.1e-3 eV in float32) |
| Forces, Kokkos vs CPU style | max abs difference 4.2e-7 eV/Å on CsPbI3 (max force 1.68 eV/Å): float32 round-off |
| NVE, CsPbI3 10240 atoms, 50 ps | no drift resolved (bound about 1 micro-eV/atom/ns); fluctuation scales as dt^2 (ratio 3.79 for halving dt) |
| Speed, one idle RTX 5060 Ti | TRACE Kokkos 4.03 ms/step at 10240 atoms, 3.00x Symmetrix MACE float32, 2.64x float32-mixed |
| Two GPUs on two machines | energies and forces match one GPU to float32 round-off (max abs dF 7.1e-7 eV/Å) |

## Setup

- Hardware: NVIDIA GeForce RTX 5060 Ti (16 GB) in each of two machines, phy-tcm-pc38 and phy-tcm-pc10 (driver
  615.71.09 on pc38), connected over TCP.
- Software:
  - LAMMPS with Kokkos 5.2.1 (CUDA, Blackwell sm_120, plus OpenMP);
  - Open MPI 4.1.6;
  - libtorch 2.11 (CUDA 12.8 runtime);
  - CUDA 13.4 compiler.
- TRACE:
  - pair styles `transformers_ace/aot` (CPU-side driver) and `transformers_ace/aot/kk` (Kokkos; neighbour list,
    cutoff filter and force accumulation on the GPU; source in `lammps/pair_style/KOKKOS/`);
  - AOTInductor packages `d416_*` with float32 weights, forces and virial, and a float64 energy sum.
- Comparison code: Symmetrix MACE (commit 202af15, Kokkos, `float32` and `float32-mixed`), with the flags
  `-k on g 1 -sf kk -pk kokkos newton on neigh half` for both codes.
- Models, which are not the same (see "Fairness" below):
  - TRACE `model_h100.pt`: CsPbI3 only, 1 layer, 64 channels, 131,877 parameters.
  - MACE-MP-0b3-medium: foundation model, 2 layers, 128 channels, 9,063,204 parameters
    (`head_to_head_symmetrix/README.md`).

## 1. Energy precision (`benchmark_conservation/README.md`, step 1)

The deployed model used to sum per-atom energies and per-species reference energies in float32. That adds up to
one float32 ulp of the total on every sum: 0.03 eV at 3.3e5 eV for CsPbI3 10k, and the amount changed when LAMMPS
rebuilt the neighbour list. The sum is now float64 (`transformers_ace/deploy.py`). Forces and virial stay float32.

- Test (`tests/test_deploy_energy_precision.py`): 256 atoms, a total of 6.5e5 eV, bound 64 eps32 sum_i |E_i| =
  3.0e-4 eV. Error 6.1e-3 eV before the change, 2.7e-9 eV after.
- On the GPU, atoms unmoved:
  - CsPbI3 10k: the energy jump at `reset_timestep` fell from 0.031 eV to 9e-6 eV.
  - Water: the spread across a neighbour rebuild fell from 9.8e-4 eV (one ulp) to 5e-5 eV.
- What remains is the per-atom float32 error summed in an order that varies between runs (GPU atomic adds). Only a
  float64 model would remove it.

## 2. NVE energy conservation (`benchmark_conservation/`)

CsPbI3, 10240 atoms, velocities from 400 K, 50 ps at dt = 2 fs and 1 fs, the first 1 ps discarded. Drift is the
least-squares slope of the total energy, with a block-averaged standard error. Fluctuation is the standard deviation
about that line.

| run | drift (micro-eV/atom/ns) | fluctuation (micro-eV/atom) |
|---|---:|---:|
| TRACE Kokkos 2 fs | -0.03 +- 0.39 | 0.114 |
| TRACE Kokkos 1 fs | -0.14 +- 0.20 | 0.030 |
| TRACE CPU style 2 fs | +0.13 +- 0.38 | 0.112 |
| Symmetrix float32 2 fs | -0.37 +- 0.20 | 0.062 |
| Symmetrix float32 1 fs | -0.04 +- 0.05 | 0.016 |
| Symmetrix float32-mixed 2 fs | -0.31 +- 0.20 | 0.062 |
| Symmetrix float32-mixed 1 fs | +0.01 +- 0.06 | 0.016 |

All five criteria pass:
- C1, stability: all seven runs completed, with 0 dangerous neighbour builds.
- C2, TRACE drift no larger than Symmetrix float32 within 2 SE.
- C3, the fluctuation drops 3.79x when dt is halved; Symmetrix gives 3.97x and 3.84x. That is close to the 4x of the
  integrator's dt^2 error, so round-off is not what limits the energy.
- C4, no drift appears at the smaller dt.
- C5, the Kokkos and CPU styles agree.

Reading the numbers:
- No drift is resolved in any run. For the whole cell, the bound is about 10 meV per ns.
- 50 ps cannot rank the codes at this level, and the bound is all that C2 tests.
- The fluctuations of the two codes are not a like-for-like comparison: the models and trajectories differ (mean
  temperature 404 K vs 383 K).
- Discarding 2 ps or 5 ps instead of 1 ps leaves every drift within 2.1 SE of zero.

## 3a. Speed on one idle GPU (`benchmark_timing_pc38/`)

pc38, with no other process on the GPU in any of the 36 runs. Each run: 30 warm-up steps, then 100 timed MD steps.
The table gives ms per step, the median of 3 interleaved repeats; the spread between repeats is at most 0.3% for
TRACE Kokkos, 3.3% for the TRACE CPU style (water) and 0.7% for Symmetrix.

| system | atoms | TRACE CPU style | **TRACE Kokkos** | Symmetrix float32 | Symmetrix float32-mixed | Kokkos vs float32 | Kokkos vs mixed |
|---|---:|---:|---:|---:|---:|---:|---:|
| CsPbI3 | 10240 | 4.49 | **4.03** | 12.11 | 10.62 | 3.00x | 2.64x |
| CsPbI3 | 20480 | 8.96 | **7.85** | 23.51 | 21.36 | 2.99x | 2.72x |
| water (cost only) | 11664 | 10.38 | **10.10** | 33.46 | 28.49 | 3.31x | 2.82x |

- At 2 fs, TRACE Kokkos runs 42.9 ns/day on 10240 atoms and 22.0 ns/day on 20480 atoms. The cost per atom is the
  same at both sizes (0.39 and 0.38 µs per atom per step).
- The Symmetrix numbers repeat its earlier pc38 measurement (12.14 / 23.64 / 33.77 ms) to within 1%.
- Water measures cost only. The TRACE checkpoint has never seen H or O: the cost is real, but the forces are not
  physical.

## 3b. Two GPUs, two machines (`benchmark_multigpu/`)

TRACE Kokkos with 2 MPI ranks, one on pc10's GPU and one on pc38's, plus 2 ranks on one GPU as a control.
Everything is compared with 1 rank on 1 GPU, at step 0.

| system | run | dE, whole cell (eV) | max abs dF (eV/Å) | dP/P |
|---|---|---:|---:|---:|
| CsPbI3 10240 | 2 ranks, one GPU | 7.0e-6 | 4.8e-7 | 2.4e-8 |
| CsPbI3 10240 | pc10 + pc38 | 8.0e-6 | 4.3e-7 | 0 |
| CsPbI3 20480 | 2 ranks, one GPU | 7.0e-6 | 5.4e-7 | 1.2e-8 |
| CsPbI3 20480 | pc10 + pc38 | 3.0e-6 | 7.1e-7 | 1.2e-8 |

- Each rank owned half the atoms, with about 4600 ghost atoms per rank at 10240 atoms. Rank placement was logged:
  rank 0 on pc10 and rank 1 on pc38, each running on its own GPU.
- The force differences are 2-6 float32 ulps, the same round-off as between the two pair styles on one GPU.
- The pass criteria (1e-4 eV, 1e-5 eV/Å, 1e-5) are met with a margin of at least 10x.

## Fairness and limits

- **Different models.** TRACE here is a 131,877-parameter model trained on CsPbI3. MACE-MP-0b3-medium is a
  9,063,204-parameter foundation model trained on
  MPtrj (Batatia et al., arXiv:2401.00096). The speed table compares what each code costs per step with its
  deployed model, on the same GPU and the same structures. It is not a comparison of the two architectures at
  equal size or equal accuracy, and this write-up makes no accuracy claim against DFT.
- **Precision.** Both codes run float32 forces. TRACE's total energy is summed in float64; its per-atom energies
  are float32.
- **Water.** It enters only as a cost test, because the benchmark checkpoint is CsPbI3-only. A water NVE test
  needs a TRACE model trained on water. That run was attempted, diagnosed and dropped before any CsPbI3 result was
  analysed (`benchmark_conservation/README.md`, amendment).
- **Two-GPU speed is not measured.** pc10's GPU was running another user's job, so only the correctness half is
  done. Kokkos did not detect GPU-aware MPI there, so ghost-atom data goes through host memory over TCP. Expect a
  communication cost that one-machine numbers do not show.
- **Earlier pc10 numbers.** The ones in `kokkos_pair_style/README.md` were taken on a shared machine. They are 4-6%
  slower for TRACE and are superseded by 3a.

## Reproduce

Run the inputs and run scripts in each directory's `logs/` folder from a LAMMPS build that has both pair styles. The
scorers for the NVE and two-GPU checks are `benchmark_conservation/analyse_nve.py` and
`benchmark_multigpu/score_multigpu.py`. The precision test runs in the normal suite:
`python -m pytest tests/test_deploy_energy_precision.py`.
