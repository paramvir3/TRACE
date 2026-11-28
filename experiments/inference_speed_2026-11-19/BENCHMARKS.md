# TRACE in LAMMPS: precision, energy conservation and speed (2026-11-21/23)

One write-up of the four benchmark steps agreed on 2026-11-21, for CsPbI3 and (2026-11-23) liquid water. Every number
below is measured; each section names the
directory that holds its logs, scripts and pass criteria, which were written down before the runs.

## Summary

| what | result |
|---|---|
| Total energy | summed in float64; error of a 6.5e5 eV total 2.7e-9 eV (was 6.1e-3 eV in float32) |
| Forces, Kokkos vs CPU style | max abs difference 4.2e-7 eV/Å on CsPbI3 (max force 1.68 eV/Å), 1.9e-6 eV/Å on water (3.20 eV/Å): float32 round-off |
| NVE, CsPbI3 10240 atoms, 50 ps | no drift resolved (bound about 1 micro-eV/atom/ns); fluctuation scales as dt^2 (ratio 3.79 for halving dt) |
| NVE, water 11664 atoms, 10 ps | fluctuation ratio 4.62 for halving dt; drift at 0.5 fs 0.2-0.6 meV/atom/ns over repeated runs (its dt dependence not established) |
| LAMMPS vs the trained model (float64) | max abs dF 7.4e-6 eV/Å water, 1.4e-6 eV/Å CsPbI3, with the edge-vector fix of 2026-11-24 (before it: up to 1.2e-4 eV/Å in water) |
| Speed, one idle RTX 5060 Ti | TRACE Kokkos 3.25 ms/step at 10240 atoms of CsPbI3 (53.2 ns/day at 2 fs), 6.38 ms/step at 20480; 8.74 ms/step for 11664 atoms of water (4.9 ns/day at 0.5 fs) (2026-11-24; first measured 4.03, 7.85, 10.27) |
| Two GPUs on two machines | agree with the float64 trained model as closely as one GPU (max abs dF 7.6e-6 eV/Å water, 1.5e-6 CsPbI3); at 50k atoms 1.61x (CsPbI3) and 1.64x (water) faster than one GPU; NVE (four seeds, up to 50 ps) and NPT unchanged |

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
  - AOTInductor packages `d416_*` (CsPbI3) and `w1_water` (water), same export flags: float32 weights, forces and
    virial, and a float64 energy sum.
- Kokkos flags: `-k on g 1 -sf kk -pk kokkos newton on neigh half`.
- Models, both TRACE v2 with 1 layer, 64 channels, r_max 6 Å, l_max 2:
  - CsPbI3: `model_h100.pt`, trained on CsPbI3 only, 131,877 parameters.
  - Water: the model trained on `training_examples/water_ccsd` (epoch 77 of a July 2026 run). It predates the
    equivariant attention layer scale (commit `781a701`), so that one tensor was projected onto the per-irrep
    layout. That restored rotation invariance (energy change under rotation of a 768-atom frame: 3.7e-2 eV ->
    7.6e-6 eV) and left the bulk force RMSE on its data unchanged at 0.127 eV/Å (`benchmark_water/README.md`).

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

## 2. NVE energy conservation

### CsPbI3 (`benchmark_conservation/`)

10240 atoms, velocities from 400 K, 50 ps at dt = 2 fs and 1 fs, the first 1 ps discarded. Drift is the
least-squares slope of the total energy, with a block-averaged standard error. Fluctuation is the standard deviation
about that line.

| run | drift (micro-eV/atom/ns) | fluctuation (micro-eV/atom) |
|---|---:|---:|
| TRACE Kokkos 2 fs | -0.03 +- 0.39 | 0.114 |
| TRACE Kokkos 1 fs | -0.14 +- 0.20 | 0.030 |
| TRACE CPU style 2 fs | +0.13 +- 0.38 | 0.112 |

The pre-registered criteria pass (full record in `benchmark_conservation/README.md`):
- stability: every run completed, with 0 dangerous neighbour builds and no lost atoms;
- the fluctuation drops 3.79x when dt is halved, close to the 4x of the integrator's dt^2 error, so round-off is
  not what limits the energy;
- no drift appears at the smaller dt;
- the Kokkos and CPU styles agree within 2 SE.

Reading the numbers:
- No drift is resolved in any run: every slope is within 2 SE of zero. The bound is about 1 micro-eV/atom/ns, or
  about 10 meV per ns for the whole cell.
- Discarding 2 ps or 5 ps instead of 1 ps leaves every drift within 2.1 SE of zero.

### Water (`benchmark_water/`)

11664 atoms, velocities from 300 K, 10 ps at dt = 0.5 fs and 0.25 fs, the first 1 ps discarded; same measures.

| run | drift (micro-eV/atom/ns) | fluctuation (micro-eV/atom) |
|---|---:|---:|
| TRACE Kokkos 0.5 fs | +187 +- 136 | 2.80 |
| TRACE Kokkos 0.25 fs | +61 +- 26 | 0.61 |
| TRACE CPU style 0.5 fs | +409 +- 129 | 3.05 |

The pre-registered criteria pass:
- stability: every run completed, with 0 dangerous builds and no lost atoms;
- the fluctuation ratio is 4.62 (4.83 and 4.26 with 2 ps or 5 ps discarded);
- the drift does not grow at the smaller dt;
- the Kokkos and CPU styles agree within 2 SE.

Reading the numbers:
- Unlike CsPbI3, water shows a positive drift at 0.5 fs: 0.2-0.4 meV/atom/ns, resolved at 3.2 SE for the CPU
  style and at 1.4 SE for Kokkos.
- ~~The drift falls about 3x when dt is halved~~. **Corrected 2026-11-24:** two reruns of the 0.5 fs Kokkos run gave
  +444 +- 168 and +503 +- 151 micro-eV/atom/ns, so the +187 in the table is the low end of the run-to-run spread.
  How the drift depends on dt is not established. The fluctuation ratio (4.62), the pre-registered test, stands.
- With 10 ps the SEs are 30-75% of the drifts.

## 3a. Speed on one idle GPU (`benchmark_timing_pc38/`, `benchmark_water/`)

pc38, with no other process on the GPU in any of the 36 runs. Each run: 30 warm-up steps, then 100 timed MD steps.
The table gives ms per step, the median of 3 interleaved repeats; the spread between repeats is at most 0.3% for
TRACE Kokkos and 3.3% for the CPU style (water).

| system | atoms | TRACE CPU style | **TRACE Kokkos** | Kokkos ns/day at 2 fs | Kokkos µs/atom/step |
|---|---:|---:|---:|---:|---:|
| CsPbI3 | 10240 | 4.49 | **4.03** | 42.9 | 0.39 |
| CsPbI3 | 20480 | 8.96 | **7.85** | 22.0 | 0.38 |
| water, untrained H/O (cost test, 2026-11-22) | 11664 | 10.38 | **10.10** | - | 0.87 |
| water, water-trained model (2026-11-23) | 11664 | 10.48 | **10.27** | 4.2 at 0.5 fs | 0.88 |

**Update 2026-11-24** (`tier5_symmetric_cg/README.md`, sections D and E). These are the edge-vector-fixed binaries,
with packages exported with 5.1 (`--symmetric-cg`), 5.7 (`--merged-value-out`) and 5.2 (`--cg-strategy auto`).
pc38, idle GPU, median of 3 interleaved repeats (`tier5_symmetric_cg/README.md`, section F):

| system | atoms | TRACE CPU style | **TRACE Kokkos** | Kokkos ns/day | Kokkos µs/atom/step |
|---|---:|---:|---:|---:|---:|
| CsPbI3 | 10240 | 4.03 | **3.45** | 50.1 at 2 fs | 0.34 |
| CsPbI3 | 20480 | 7.83 | **6.63** | 26.1 at 2 fs | 0.32 |
| water, water-trained model | 11664 | 9.88 | **9.47** | 4.6 at 0.5 fs | 0.81 |

With 5.1 and 5.7 only (section E): 3.63, 6.98 and 9.69 ms with Kokkos.

With the fused cutoff filter (G-1) and the fused softmax (G-2b; `tier5_symmetric_cg/README.md`, sections G-1 and G-2),
Kokkos and CPU style (ms per step): CsPbI3 10240 3.25 / 3.95; CsPbI3 20480 6.38 / 7.75; water 8.74 / 9.62.

The table above (2026-11-21/23) is kept as the record of that date.

- The cost per atom is the same at both CsPbI3 sizes: the step time scales linearly with the number of atoms.
- The Kokkos style is 1.11-1.14x faster than the CPU-side driver on CsPbI3 and 1.03x on water.
- The water-trained package was timed against the untrained one in the same interleaved run (2026-11-23): both
  gave 10.27 ms with Kokkos. The cost does not depend on the weights, so the untrained cost test stands.
- The same untrained package measured 10.10 ms on 2026-11-22 and 10.27 ms on 2026-11-23 (1.7% apart). CPU load
  was higher on the second day (2.0-2.4 against 0.85-2.25); that is a possible cause, not a checked one.
- Water costs 2.3x more per atom than CsPbI3 at the same 6 Å cutoff. It has 5.2x more neighbours per atom in the
  7 Å list (148.6 against 28.6, from the LAMMPS logs), so the cost grows much less than the neighbour count.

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

**Update 2026-11-25** (`tier5_symmetric_cg/README.md`, sections H-L). With packages sized for one rank (the earlier
whole-system packages measured their padding), and pc10's GPU free:

| system | atoms | 1 GPU | pc10 + pc38 | speed-up |
|---|---:|---:|---:|---:|
| CsPbI3 | 10240 | 3.309 ms | 3.710 ms | 0.89x |
| CsPbI3 | 20480 | 6.486 ms | 5.294 ms | 1.23x |
| water | 11664 | 9.054 ms | 7.654 ms | 1.18x |
| CsPbI3 | 51200 | 17.16 ms | **10.65 ms** | **1.61x** |
| water | 54000 | 44.13 ms | **26.93 ms** | **1.64x** |

- The 10-20k rows are with the default MPI settings and LAMMPS's own force return.
- The 50k rows include two exact changes:
  - the Open MPI eager limit raised to 512 KB (the 113 KB halo messages had gone through the rendezvous protocol);
  - ghost forces returned as float32 (`newton off`).
- At 50k atoms each rank does half the model work. What remains is the halo exchange over 1 Gb/s Ethernet, with MPI
  that is not GPU-aware.
- 10 ps of NVE at 50k atoms on two GPUs matches one GPU within 2 SE in drift, with fluctuation ratios 0.94-1.00.

**Update 2026-11-26/27** (`tier5_symmetric_cg/README.md`, sections M-O). The remaining two-GPU checks, all on
pc10 + pc38 with the float32 force return and the Open MPI eager limit of 512 KB; all pre-registered bars pass.

- **Pressure tensor at step 0** (section M), 1 GPU against 2 GPUs, both force-return paths, 10k-54k atoms:

| system | max abs dP / max abs P | max abs dF (eV/Å) | abs dE, whole cell (eV) |
|---|---:|---:|---:|
| CsPbI3 51,200 | <= 5.1e-8 | <= 5.1e-7 | <= 9.2e-6 |
| water 54,000 | <= 3.8e-7 | <= 2.2e-6 | <= 3.0e-5 |
| CsPbI3 10,240 / 20,480 | <= 1.3e-7 | <= 5.4e-7 | <= 1.8e-5 |
| water 11,664 | <= 2.0e-7 | <= 2.4e-6 | <= 1.6e-5 |

- **Smaller systems with the float32 return** (section M), ms per step: CsPbI3 10,240 3.53 (0.94x of one GPU), CsPbI3
  20,480 5.10 (1.27x), water 11,664 7.33 (1.24x). The float32 return saves 3.7-4.8% at these sizes, 1.6-3.2% at 50k.
- **NPT**, 5 ps, Nose-Hoover at 1 bar, 50k atoms (section M):
  - CsPbI3: the volume follows the one-GPU run to 1.7e-11 relative at 1 ps, through a 5% expansion from 6000 bar.
  - Water: the last-half means of V, P, PE and T agree within 3 block SE.
  - Speed: 1.56x and 1.59x.
- **NVE, three more seeds and longer runs** (section N). CsPbI3 51,200 for 50 ps at 2 fs and water 54,000 for 25 ps
  at 0.5 fs, seeds 7, 2027 and 31415:

| system | drift, 1 GPU (micro-eV/atom/ns) | drift, 2 GPUs | largest difference | fluctuation ratio | ms per step, 1 GPU / 2 GPUs |
|---|---:|---:|---:|---:|---:|
| CsPbI3, 50 ps | -0.65 to -0.85 | -0.70 to -0.84 | 0.42 SE | 1.00-1.02 | 17.4 / 10.9 (1.60x) |
| water, 25 ps | +285 to +317 | +296 to +308 | 0.68 SE | 0.98-1.02 | 45.3 / 28.1 (1.61x) |

  - Over the three seeds the mean paired drift difference is -0.03 +- 0.02 (CsPbI3) and +4.8 +- 7.2 (water)
    micro-eV/atom/ns.
  - Water's drift varies with the seed by more than one run's SE (+285 to +317 here, +446 for seed 1428 at 10 ps).
    A water drift is therefore quoted over seeds.
  - Two runs cut by a reboot of pc10 were repeated in full; their partial logs are kept and not scored.
- **Two GPUs against the float64 trained model, directly** (section O):
  - the section 4 structures and bars, four configurations (two rank packages, both force-return paths), 40 runs;
  - worst max abs dF 7.6e-6 eV/Å for water (one GPU 7.4e-6), 1.5e-6 for CsPbI3 (1.4e-6), 4.1e-6 for the clusters at
    150 Å (4.3e-6);
  - worst pressure 6.6e-6 relative, worst energy 1.0e-6 eV/atom;
  - the clusters ran with one rank holding no atom.

## 4. Agreement with the trained model, end to end (`tier5_symmetric_cg/README.md`, sections A-D)

The reference is the training code's own calculator (`flashace.calculator.TransformersACECalculator`) in float64. LAMMPS
`run 0` was run on pc38 with both pair styles and both packages.
- Structures: 6 water frames (bulk 768 and 1536 atoms; clusters of 12 and 3 atoms; the clusters also translated by
  150 A), and CsPbI3 640 atoms, as is and rattled.
- Bars: |dE| <= 1e-5 eV/atom, max abs dF <= 1e-4 eV/A, pressure <= 1e-5 relative.

| | before 2026-11-24 | with the edge-vector fix |
|---|---:|---:|
| water, max abs dF (eV/A) | 1.23e-4 (fails) | 7.4e-6 |
| water clusters at 150 A, max abs dF | 4.4e-4 (fails) | 4.3e-6 |
| CsPbI3, max abs dF | 1.2e-5 | 1.4e-6 |
| pressure, worst (rel) | 2.9e-5 (fails) | 6.5e-6 |

- Cause of the failure: the pair styles passed absolute positions in float32. A coordinate of 10-200 A is rounded by
  1e-6 to 1.5e-5 A, and water's stiff O-H bonds turn that into force. Given those float32 coordinates, the exact
  model reproduced LAMMPS to <= 7e-6 eV/A, so the model, the splines and the kernels were not the cause.
- The fix: each atom's float32 rounding residual is passed through the package's per-edge shift input, so edge
  vectors carry only the rounding of |r_ij|. No package needs re-exporting. `TRACE_AOT_FLOAT32_EDGES=1` restores the
  old behaviour.
- Cost per MD step: +0.6-0.7% with Kokkos and up to +2.6% with the CPU-side style. The timings in 3a predate the fix.
- The splines alone (float64, against the exact program) contribute at most 2.5e-6 eV/A in water and 2.3e-7 eV/A in
  CsPbI3.

## Limits

- **Model.** The timings are for one 131,877-parameter model; cost grows with layers, channels and l_max. This
  write-up makes no accuracy claim against DFT.
- **Precision.** Forces, virial and per-atom energies are float32; the total energy is summed in float64.
- **Water.** It has a water-trained model only since 2026-11-23, as described above. A first water NVE run with the
  CsPbI3-only checkpoint, which was never trained on H or O, blew up. It was diagnosed and dropped
  (`benchmark_conservation/README.md`, amendment). The two-GPU correctness check for water has since passed (`benchmark_water/README.md`, section 4; max abs dF 1.9e-6 eV/Å).
- **Two-GPU speed** was first not measurable (pc10's GPU was busy). It was measured on 2026-11-25 (section 3b, update).
  Kokkos does not detect GPU-aware MPI on these machines, so ghost-atom data goes through host memory over TCP.
- **More than two GPUs** was not tested (two machines with one GPU each). Communication is not overlapped with
  computation, and at 10,240 CsPbI3 atoms two GPUs are slightly slower than one (0.94x).
- **Earlier pc10 numbers.** The ones in `kokkos_pair_style/README.md` were taken on a shared machine. They are 4-6%
  slower for TRACE and are superseded by 3a.

## Reproduce

Run the inputs and run scripts in each directory's `logs/` folder from a LAMMPS build that has both pair styles. The
scorers for the NVE and two-GPU checks are `benchmark_conservation/analyse_nve.py`,
`benchmark_water/analyse_water_nve.py` and `benchmark_multigpu/score_multigpu.py`. The precision test runs in the normal suite:
`python -m pytest tests/test_deploy_energy_precision.py`.
