# Rigorous benchmarks: energy precision and NVE conservation (2026-11-21)

Plan agreed with the user on 2026-11-21: (1) float64 total energy, (2) NVE energy conservation, (3) timing on an
idle pc38, then 1 vs 2 GPUs (pc10 + pc38), (4) one write-up. Timing tests run only on idle GPUs; steps 1-2 measure
no timing and may share a GPU (the user, 2026-11-21: pc38 "as full time ... its not a timing test").

## Step 1: the exported total energy is summed in float64 — PASSED

Change: `transformers_ace/deploy.py` (`LAMMPSEnergyModel.forward` sums per-atom energies and reference energies in
float64; reference energies stored in float64). Forces and virial unchanged (float32). No C++ change (the three pair
styles read the energy with `item<double>()`).

Test first (`tests/test_deploy_energy_precision.py`, 3 tests; 256 atoms, CsPbI3-sized reference energies, total
6.5e5 eV; bar = 64 eps32 * sum_i |E_i| = 3.0e-4 eV): red before (error 6.1e-3 eV, energy float32), green after
(error 2.7e-9 eV). Mac suite after the change: 2217 passed, 41 skipped, 2 xfailed (2214 + 3).

GPU check (pc10, sharing the GPU with another user's job; packages `d416_*` = `d415_*` flags + this change):

- water, frozen positions, 130 evaluations across a neighbour rebuild: d415 jumps between 8748.155273 and
  8748.154297 eV (one float32 ulp, 9.8e-4 eV); d416 stays within 8748.154836-8748.154886 eV (spread 5e-5 eV). The
  remaining spread is the per-atom float32 error with order-nondeterministic GPU atomic sums (~sqrt(N) eps32 |E_i|);
  removing it needs a float64 model. (The pre-stated bar "unchanged across the rebuild" was too strict for that
  reason; the derived bound of the test is met.)
- CsPbI3 10k, the energy at `reset_timestep` (atoms unmoved): d415 jumps 0.031 eV, d416 9e-6 eV. Kokkos vs CPU style
  (d416) at step 0: 4e-6 eV. Export self-checks of d416: |dF| <= 4.8e-7 eV/A, as d415.

## Step 2: NVE energy conservation — PRE-REGISTERED (written before any result)

Runs on pc38 (GPU shared with the user's GRACE jobs), `run.sh` and inputs in `/home/bp443/pa483/tmp/nve/` (copied
to `logs/` here when done). `neigh_modify delay 0 every 1 check yes`; velocities seeded (1428), zero momentum and
angular momentum; energies printed with 12 significant digits, unnormalised.

| system | atoms | T0 | dt (standard / half) | length |
|---|---:|---:|---|---|
| CsPbI3 | 10240 | 400 K | 2 fs / 1 fs | 50 ps |
| water | 11664 | 300 K | 0.5 fs / 0.25 fs | 10 ps |

Codes: TRACE Kokkos (`d416`), TRACE CPU style (`d416`, standard dt only), Symmetrix MACE float32 and float32-mixed
(Kokkos, same models as the speed benchmark).

Measures (per run, from the TotEng series, first 1 ps discarded as the initial transient):
- drift = slope of a least-squares line, in meV/atom/ns, with its standard error from the residuals' block average;
- fluctuation = standard deviation of the residuals, in meV/atom.

Pass criteria for TRACE (Kokkos):
- C1, stability: every run completes, no lost atoms, 0 dangerous neighbour builds.
- C2, conservation against the float32 reference code: |drift_TRACE| <= |drift_Symmetrix float32| + 2 SE (combined),
  on both systems at the standard dt.
- C3, the integrator dominates the fluctuation: fluctuation(dt) / fluctuation(dt/2) between 2 and 8 (4 for a
  symplectic integrator's dt^2 shadow-energy error).
- C4, no round-off drift: |drift(dt/2)| <= |drift(dt)| + 2 SE. A drift that does not shrink with dt comes from
  round-off or a non-smooth cutoff, not the integrator.
- C5, Kokkos vs CPU style at the standard dt: drifts agree within 2 SE.

### Amendment (2026-11-21 09:35 GMT, before any CsPbI3 result was analysed): water dropped

The TRACE water NVE run at 0.5 fs heated from 300 K to 5470 K in the first 20 fs, ran away, and lost atoms at 6 ps.
Diagnosed, not a conservation result: the checkpoint used by every speed benchmark (`training/h100_run/model_h100.pt`)
is a CsPbI3-only model (`training/README.md`); its H and O embeddings were never trained (the frozen-water potential
energy is +0.75 eV/atom). The water speed benchmark (frozen positions) is unaffected, since its cost does not depend
on the weights, but it must be labelled as a cost test with an untrained H/O model. A water conservation test needs a
TRACE model trained on water. The TRACE water run at 0.25 fs was stopped; the Symmetrix water runs were not started.
Remaining runs (CsPbI3 only): TRACE CPU style at 2 fs, Symmetrix float32 and float32-mixed at 2 fs and 1 fs, on pc38
with the user's GRACE jobs paused (`run2.sh`). C2-C5 are scored on CsPbI3 only.

A float64 TRACE reference (small cell) needs a float64 export path that does not exist yet; it is a separate,
test-driven step, decided after these results.

### Step 2 scored (2026-11-21 ~11:40 GMT): PASSED, C1-C5

All seven CsPbI3 runs (10240 atoms, 400 K start, 50 ps; logs in `logs/`, scorer `analyse_nve.py`, output
`analyse_nve.out`) completed with 0 dangerous neighbour builds and no lost atoms. Pre-registered measures (first
1 ps discarded); drift and its block-averaged SE in **micro**-eV/atom/ns, fluctuation in micro-eV/atom:

| run | drift | SE | fluctuation | <T> (K) |
|---|---:|---:|---:|---:|
| TRACE Kokkos 2 fs | -0.025 | 0.394 | 0.114 | 404.0 |
| TRACE Kokkos 1 fs | -0.139 | 0.203 | 0.030 | 404.0 |
| TRACE CPU style 2 fs | +0.134 | 0.377 | 0.112 | 403.7 |
| Symmetrix float32 2 fs | -0.374 | 0.201 | 0.062 | 383.2 |
| Symmetrix float32 1 fs | -0.035 | 0.052 | 0.016 | 383.2 |
| Symmetrix float32-mixed 2 fs | -0.306 | 0.197 | 0.062 | 383.2 |
| Symmetrix float32-mixed 1 fs | +0.010 | 0.057 | 0.016 | 383.2 |

- C1 stability: PASS (7/7 complete, 0 dangerous builds, no lost atoms).
- C2 |drift TRACE| <= |drift Symmetrix float32| + 2 SE at 2 fs: PASS (0.025 <= 0.374 + 0.88).
- C3 fluctuation(2 fs)/fluctuation(1 fs) = 3.79, in [2, 8]: PASS (Symmetrix: 3.97 float32, 3.84 mixed). The
  fluctuation is the integrator's dt^2 shadow-energy error, not round-off.
- C4 |drift(1 fs)| <= |drift(2 fs)| + 2 SE: PASS (0.139 <= 0.025 + 0.88).
- C5 Kokkos vs CPU style at 2 fs: PASS (difference 0.16, 2 SE = 1.09).

What this does and does not show:
- No drift is resolved in any run: every slope is within 2 SE of zero, so the measurement bounds the drift at about
  1 micro-eV/atom/ns for TRACE (2 SE at 2 fs, 0.8; about 10 meV/ns for the whole 10240-atom cell), and the bound,
  not a difference between the codes, is what C2 tests. 50 ps cannot separate the codes at this level.
- Artifact check (checked after scoring; criteria unchanged): the TRACE 2 fs total energy is 27 meV (whole cell)
  away from its t = 1 ps value at one point, 23 times the fluctuation. It is the end of the initial transient
  (1.0-1.6 ps; the jumps are -27, +14, +7, -6 meV, then nothing larger than 1 meV), not a jump in the run: discarding
  2 ps or 5 ps (`analyse_nve_discard_sensitivity.out`) leaves every drift within 2.1 SE of zero, and lowers the
  TRACE 2 fs fluctuation to 0.070 (C3 ratio 3.46, still a pass). The largest drift in that check is TRACE CPU style
  with 5 ps discarded, +0.57 +- 0.27 (2.1 SE), the same sign and size as the Kokkos run's within its SE.
- The fluctuations of TRACE and Symmetrix are not a like-for-like comparison: different models (TRACE trained on
  CsPbI3 only; MACE-MP-0b3-medium, a foundation model), so different trajectories (mean T 404 K vs 383 K) and
  different force-field stiffness. The comparison is of each code against its own dt scaling (C3, C4).
- The loop times printed in the logs were measured on a GPU shared with other jobs and are not timing results.
