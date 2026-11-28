# The README's GPU benchmarks repeated on one H100 with the current code (2026-11-28)

The user, 2026-11-28: repeat "GPU performance and scaling" of the README on one H100 with the latest developments.

## Machine and code

- One NVIDIA H100 **PCIe** 80 GB (350 W), vast.ai container, driver 610.57.04, Intel Xeon Gold 6438N (64 threads).
  The README's old H100 table names "H100 80GB" without the form factor; whether it was PCIe or SXM is not recorded,
  so a difference between the two tables is not attributed to the code alone.
- Code: commit `64672f8` (branch `inference-speed-2026-11-19`, as pushed), unpacked from `git archive`.
- Python stack pinned to pc38's `trace-elec` venv (`pip freeze`): torch 2.11.0+cu128, triton 3.6.0, e3nn 0.6.0,
  numpy 2.5.3, ase 3.29.0.
- LAMMPS `stable_30Sep2026_update1` (commit 098ffde, the same as pc38), with the pair styles of `64672f8`, MPI
  (Open MPI 4.1.6, as pc38), OpenMP, MANYBODY, MC; `build-kk-aot` with Kokkos CUDA `HOPPER90` (pc38: `BLACKWELL120`),
  CUDA 13.3 nvcc (pc38: 13.4). `build_lammps.sh`.
- Inputs copied from pc38 with sha256 checked on arrival: `data.NVT`, `water.lammps-data`, `model_h100.pt`,
  `water_ccsd_june_projected.pt`.

## Pre-registered (written before any H100 run of the pair styles)

Gate. Every timing is reported only if all of these pass on the H100:
- G1: the six GPU kernel test files (`tests/test_fused_{cg,edges,softmax,attention,node_chain}_gpu.py`,
  `tests/test_generated_cg_gpu.py`) all pass.
- G2: `tests/test_lammps_pair_regressions.py` 8 passed.
- G3: LAMMPS `run 0` against the float64 training model on the 10 committed reference structures (CsPbI3 640 atoms as
  is and rattled, six water frames, two clusters 150 A from the origin; first written as "14", the count of
  reference files including the four `cases.json`, corrected after the run), both pair styles: the tool's bars,
  |dE| <= 1e-5 eV/atom, max |dF| <= 1e-4 eV/A, pressure <= 1e-5 relative.
- Every export passes its own verification (energy, forces, virial `[ok]`).

Timing protocol (pc38's, for comparability with the README's 5060 Ti table):
- CsPbI3 NVE from 400 K at 2 fs, 30 warm-up steps then 100 timed (`in.scale`); water 11,664 / 54,000 atoms with
  frozen positions, 30 + 100 force evaluations (`in.water`, pc38's `in.water.t`).
- `mpirun -np 1`, `OMP_NUM_THREADS=2`; median of 3 interleaved repeats of the `Loop time`; GPU idle checked in every
  line; peak GPU memory sampled every 100 ms.
- Styles: `kk` (`transformers_ace/aot/kk`, `-k on g 1 -sf kk -pk kokkos newton on neigh half`), `aot`
  (`transformers_ace/aot`), `ts` (`transformers_ace`, TorchScript; CsPbI3 only, the README's old second column).
- Packages: the README's export flags. Capacities for CsPbI3 10k / 20k and water 11,664 are those of pc38's README
  packages; the rest are `capacities.py`'s exact step-0 counts + 10%.
- Sizes: CsPbI3 10,240, 20,480, 40,960, 102,400 (the README's), then 204,800, 409,600, 819,200 until export or run
  fails; water 11,664 and 54,000.

Added 2026-11-28 ~11:10 UTC, still before any timing run (the user asked for publication-grade rigour):
- Repeats raised from 3 to 5, interleaved (every size and style once per round); reported as median with min-max.
  If a cell's spread (max - min) exceeds 3% of its median, it gets 5 more repeats, and the reason is recorded.
- S1, correctness at scale (pre-registered bar). The cells are exact replicas of `data.NVT`, so at step 0 the
  potential energy of n replicas must equal n x E(10,240) up to float32 per-atom round-off summed in float64:
  |E_N - n E_10k| / |E_N| <= 1e-6, for every size and style. This tests the large packages themselves, where the
  float64 check (G3) only reaches 1,536 atoms.
- S2, energy conservation: |E_tot(100) - E_tot(0)| / |E_tot| over the 100 timed steps, per size (a measurement, set
  against the README's 7.7e-8).
- Every timing line records idle GPU, load average, SM clock, temperature and power. The container cannot lock
  clocks (no host access), so clocks are recorded rather than fixed.
- Environment record per bench run: `nvidia-smi -q`, `pip freeze`, `lmp -h` of both binaries, `lscpu`, package
  metadata.
- LAMMPS's own timing breakdown (Pair / Neigh / Comm / Modify / Other) and the neighbour-list build count are read
  from each median run.

What is read off (no pass bars; measurements): ms/step, us/atom/step, ns/day, peak memory, the largest size that
exports and runs, and the energy drift over the 100 timed steps. Physics agreement of the three styles at step 0:
energies within float32 summation round-off (8 eps32 |E|).

## Results (2026-11-28, 10:07-12:02 UTC)

Full tables: `results_tables.md` (from `python collect.py logs/out`). Raw logs: `logs/` (LAMMPS logs, `.mem` traces,
gate, exports, environment, sha256 of inputs, packages and binaries).

### Gate: passed

- G1: 40 passed (pc38: 40).
- G2: 8 passed.
- G3: 20 of 20 pass (10 structures x 2 styles): worst |dE| 1.10e-6 eV/atom, max |dF| 7.84e-6 eV/A, pressure
  7.38e-6 relative (bars 1e-5, 1e-4, 1e-5; pc38's worst force 7.4e-6). `logs/out/gate_e2e.log`.
- Every export passed its own energy, force and virial verification (3 of 3 checks, 13 `.pt2` packages).
- Every one of the 155 timing lines shows no other process on the GPU; every successful run ran at 1755 MHz SM clock.

### Timing, CsPbI3 NVE at 2 fs (median of 5 interleaved repeats; 10 where the spread rule applied)

| atoms | `aot/kk` ms/step | `aot` ms/step | `transformers_ace` (TorchScript) ms/step | kk us/atom/step | kk ns/day | kk peak GPU memory |
|---:|---:|---:|---:|---:|---:|---:|
| 10,240 | 2.125 | 2.694 | 55.38 | 0.2075 | 81.3 | 0.75 GiB |
| 20,480 | 3.635 | 4.694 | 97.85 | 0.1775 | 47.5 | 0.87 GiB |
| 40,960 | 6.783 | 9.585 | 183.9 | 0.1656 | 25.5 | 1.10 GiB |
| 102,400 | 16.20 | 23.68 | 443.1 | 0.1582 | 10.7 | 1.86 GiB |
| 204,800 | 31.61 | 46.58 | out of memory | 0.1543 | 5.47 | 3.06 GiB |
| 409,600 | 62.09 | 91.70 | out of memory | 0.1516 | 2.78 | 5.43 GiB |
| 819,200 | 123.7 | 184.6 | out of memory | 0.1510 | 1.40 | 10.2 GiB |
| 1,638,400 | 247.6 | 372.6 | out of memory | 0.1512 | 0.698 | 19.6 GiB |
| 3,276,800 | 496.1 | 744.9 | out of memory | 0.1514 | 0.348 | 38.5 GiB |

Water (frozen positions, force evaluation; ns/day at 0.5 fs as in the README): 11,664 atoms kk 4.905 / aot 5.208
ms/step (8.81 / 8.30 ns/day); 54,000 atoms kk 21.85 / aot 24.22 ms/step (1.98 / 1.78 ns/day).

- ns/day: dt x 86400 s / (s per step); for CsPbI3 equal to LAMMPS's own `Performance:` line in every cell.
- Spread (max - min over the repeats): kk <= 2.2% everywhere (<= 0.5% from 40,960 atoms on). Three cells exceeded the
  pre-registered 3% and got rounds 6-10: `aot` 10,240 (13.9% over 10; one slow run, round 1 at 3.03 ms, rounds 2-10
  in 2.66-2.77), TorchScript 10,240 (4.9%), `aot` 40,960 (4.9%). Their medians moved by at most 0.8% with the extra
  rounds. `aot` builds its neighbour lists on the host (Neigh 10-19% of its step against <= 0.2% for kk), which is
  where its larger run-to-run spread can come from (not separately tested).
- Where the time goes (LAMMPS breakdown of the median run): kk Pair 96.5-99.7%; `aot` Pair 74-86% and Neigh 10-19%.
- TorchScript runs out of GPU memory from 204,800 atoms on in every attempt (rounds 1-2), each time requesting one
  block of 26, 52, 104, 209 and 417 GiB (doubling with the system). Rounds 3-5 left these cells out.

### Physics and correctness at scale

- S1 (pre-registered, |E_N - n E_10k| / |E_N| <= 1e-6): 125 of 125 runs pass, every size, style and repeat; worst
  4.6e-10, which is the resolution of the 10 printed digits. This covers the packages up to 3,276,800 atoms.
- The three styles agree at step 0 to the printed digits (<= 0.001 eV of 3.3e6 eV at 102,400 atoms).
- S2: |E_tot(100) - E_tot(0)| / |E_tot| over the timed 100 steps <= 2.1e-8 at every size (README: 7.7e-8).

### Memory

- Peak GPU memory of the run (kk) is 12.3 KiB per atom at 3.3M atoms (38.5 GiB). The export peaks match the run peaks
  (819,200: 9.8 GiB export, 10.2 GiB run; 3.3M: 36.3 / 38.5 GiB), so the export figure is the package's own fixed
  buffers, not an artifact of a small verification structure.
- Old code on the README's H100: export failed at 153,600 atoms (88.7 GiB) and 102,400 needed ~47 GiB to export.
  Now 102,400 atoms exports at 1.9 GiB and 3,276,800 at 36.3 GiB.
- Not measured: the largest size that fits. Linear extrapolation of 12.3 KiB/atom to 79 GiB gives about 6.7M atoms;
  this is a hypothesis.

### Against the README's earlier tables

- README H100 table (old code, H100 80GB of unrecorded form factor): `aot` 29.25 ms/step at 10,240 and 235.84 at
  102,400. Now `aot` 2.694 and 23.68 (10.9x and 10.0x), kk 2.125 and 16.20 (13.8x and 14.6x).
- TorchScript, the same path then and now: 49.63 / 349.96 ms/step then, 55.38 / 443.1 now (1.12x and 1.27x slower).
  The torch version and the card's form factor both differ, so the cause is not identified; it means the
  hardware-plus-library baseline here is not faster than the old one, so the 10-15x above is not a hardware gain.
- pc38 RTX 5060 Ti (README Kokkos table, same packages' flags and protocol): kk 3.25 / 6.38 ms/step for CsPbI3
  10,240 / 20,480 and 8.74 for water 11,664; the H100 gives 2.125 / 3.635 / 4.905 (1.53x, 1.76x, 1.78x).

### Run record (what went wrong, and why no result is affected)

- mpirun waited ~120 s at every start (hwloc's X probe hit the container's caddy proxy on port 6006). Found by
  strace; `HWLOC_COMPONENTS=-gl` in `env.sh`. The first gate run was stopped (`logs/logs/gate_hung_hwloc.log`).
- `gate.sh`'s structure loop also picked up pc38's old force dumps (`f.*.data`); the scorer reads only the cases in
  `cases.json`, so no score was affected. The skip is now in the script.
- I overwrote `gate.sh` while it ran; that gate run was stopped and the whole gate re-run (`gate_run2_stopped.log`).
- The TorchScript model was first exported with `deploy.py`'s default `--device cpu` and failed on the GPU; the
  timing run was stopped (`logs/out_stopped_ts_cpu/`), the model re-exported with `--device cuda` (step-0 energy
  equal to `aot`'s to all 10 printed digits) and all timing restarted from round 1.
- Two memory samplers of the stopped runs kept running (one from round 1, one from round 3) until 11:53 UTC, polling
  NVML at 10 Hz and writing to files outside the results. kk timings of round 1 and round 5 agree within 0.2%, and
  rounds 6-10 (without them) reproduce the medians, so no measurable effect.
- The load average (2-6) is the host's: inside the container only the LAMMPS process used CPU.
- Not done: clock locking (no host access; SM clock 1755 MHz in every timing line), the size limit, multi-GPU.

## Size limit on one H100 (pre-registered 2026-11-28 ~12:20 UTC, before the runs)

The user, 2026-11-28: "measure the real limit". `limit.sh`, `in.limit`.
- Sizes, largest first: 6,553,600 (20 x 32 x 1 cells), 5,734,400 (20 x 28), 4,915,200 (20 x 24); the first that
  exports (3 of 3 checks) and runs with both `aot/kk` and `aot` is the measured limit. Capacities as before
  (`capacities.py` + 10%). The cells are thin slabs (71 A in z), so ghosts are 21% of the owned atoms; a more cubic
  cell of the same atom count has fewer ghosts and needs less memory, so the limit is geometry-dependent.
- Correctness at the new sizes (step 0 of an exact replica; pass bars): PotEng = n E(10,240) to 1e-6 relative;
  sum_i |F_i|^2 = n S(10,240) to 1e-5 relative; max_i |F_i|^2 = M(10,240) to 1e-5 relative. The force sums are the
  check against silent 32-bit index overflow in a kernel: near 6.5M atoms some buffers reach ~2^31 elements.
  References: the same input at 10,240 atoms (both styles) and at 3,276,800 (kk).
- Timing: one run of the in.scale protocol (30 + 100 steps) per style at the limit; a measurement, not the 5-repeat
  table.

### Size limit: result (2026-11-28 12:09-12:22 UTC; `logs/out/log.limit_*`, `logs/logs/limit.log`)

- **6,553,600 atoms (20 x 32 x 1 cells; 125.0M edges) export and run on one H100 with both styles**, the first size
  tried, so the search stopped there. Export 243 s, 74.5 GiB peak, 3 of 3 checks.
- `aot/kk` 994.5 ms/step (0.152 us/atom/step, 0.174 ns/day), 78.1 GiB of 79.2 GiB; `aot` 1515.4 ms/step, 75.8 GiB.
  One run each (not the 5-repeat protocol). The 10,240 and 3,276,800 references in the same session reproduce the
  table (2.15 / 3.06 and 496.0 ms/step).
- Checks at step 0, against the 10,240-atom cell of the same style (bars 1e-6, 1e-5, 1e-5), all **pass**:

| style | atoms | PotEng vs n E | sum \|F\|^2 vs n S | max \|F\|^2 vs M |
|---|---:|---:|---:|---:|
| kk | 3,276,800 | 7.6e-12 | 1.2e-9 | 5.3e-8 |
| kk | 6,553,600 | 6.5e-12 | 1.2e-9 | 4.8e-8 |
| aot | 6,553,600 | 1.8e-11 | 2.5e-10 | 5.3e-7 |

  The force sums agree to float32 round-off, so no kernel overflows a 32-bit index at this size.
- About 1.1 GiB of the card is left at 6,553,600 atoms (~85k atoms at 12.3 KiB/atom), so the next step of this
  geometry (20 x 33, 6.76M atoms, ~80.5 GiB extrapolated) would not fit; not run. The limit is for these slab cells
  (ghosts 21% of owned atoms); a more cubic cell holds more.

## Short trajectories for the data deposit (2026-11-28 12:21-12:29 UTC; `traj.sh`, `in.traj`, `in.traj_water`)

Not timing runs (they write files). `aot/kk`, 100 NVE steps from the exact replica; frames hold id, type, x, v, f.
- CsPbI3 at 400 K, 2 fs: 11 frames (every 10 steps) up to 102,400 atoms, 3 frames (every 50) from 204,800 to
  3,276,800 atoms. |E_tot(100) - E_tot(0)| / |E_tot| between 2.9e-10 and 1.4e-8.
- Water at 300 K, 0.5 fs (11,664 and 54,000 atoms), 11 frames. E_tot moves within +-0.15 eV (1.3e-4 relative end to
  end) with no trend: the O-H vibration (period ~18 steps) alternates the sampled pressure between ~0 and ~16 kbar.
  pc38's water NVE run with the same seed and timestep (`../benchmark_water/logs/log.nve_kk_0.0005`, 2026-11-22)
  moves within -1204.21 to -1204.33 eV over its first 1 ps, the same band; its step-0 E_tot is -1204.2830 eV against
  -1204.2834 here (it predates the edge-vector fix of 2026-11-24). A 100-step difference is therefore not a drift
  measure for water; the README's 10 ps runs are.
- All 11 files pass `gzip -t`; sizes 5.9 MB (10,240 atoms) to 506 MB (3,276,800); 1.1 GB in all.

## Where everything is

- In this repository (`logs/`): every LAMMPS log and memory trace, the gate, export, limit and trajectory logs, the
  environment record, `MANIFEST_sha256.txt` (all 1,076 files copied from the H100).
- Data bundle, outside git (`TRACE-h100-bundle-2026-11-28/h100_full/` on the Mac, 1.4 GB): the same files plus the 13
  packages, the TorchScript model, inputs and checkpoints, the trajectories, both LAMMPS binaries with their
  CMakeCache, the patched pair-style sources, the code snapshot `trace_64672f8.tar.gz` and the pinned requirements.
  All 1,076 files were verified against the H100's sha256 manifest after the transfer (0 mismatches).

### Correction after the push (2026-11-28 ~13:05 UTC)

The first commit of this folder (`617e933`) included pytest's seven `...current` symlinks under `logs/out/lmp_regress*/`,
which point to absolute paths on the H100 (`/root/trace-h100/...`). On GitHub's runner `actions/setup-python` failed
on them before any test ran (`EACCES ... stat .../test_a_second_pair_coeff_takescurrent`, run 46147549062). They are
removed from git; the numbered folders they pointed to, which hold the test inputs and logs, stay.
