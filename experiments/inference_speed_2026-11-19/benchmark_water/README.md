# Water benchmarks with a water-trained TRACE model (2026-11-23)

The user asked for the CsPbI3 benchmark set to be repeated for water, on pc38, with the water model trained earlier
(2026-11-23: "use these water_ccsd training example ... do the benchmarks as we did for CsPbI3"; "try this
~/Documents/Codex/2026-06-17/.../TRACE/training_examples/water_ccsd/model.pt").

## The model (checked before any benchmark)

Source: `~/Documents/Codex/2026-06-17/prior-conversation-with-codex-conversation-role-2/TRACE/training_examples/water_ccsd/model.pt`.
It is the best-validation epoch, 77; `model_last.pt` is epoch 97. Its training record gives validation RMSEs of
7.22 meV/atom (energy) and 0.110 eV/Å (force).
- Architecture: TRACE v2, 1 layer, 64 channels, r_max 6 Å, l_max 2. This is the architecture of the CsPbI3
  benchmark model.
- Data: `training_examples/water_ccsd/train.xyz` (417 frames):
  - 191 bulk frames of 768 atoms and 6 of 1536 atoms;
  - 220 clusters of 3-12 atoms in a 200 Å box.

The model was trained on 2026-07-09, two days before commit `781a701` ("Preserve equivariance in attention layer
scales"). It stores one attention residual scale per component (240 values), not one per irrep copy (112). The
current code refuses to load it.
- Its trained scales differ within an irrep copy by up to 0.41, against a mean magnitude of 0.10.
- As trained, the model is therefore not rotation-invariant. Rotating a 768-atom frame changes its energy by
  3.7e-2 eV and its forces by up to 4.0e-2 eV/Å.

Conversion: the scale is averaged over the 2l+1 components of each irrep copy, which is the equivariant
projection onto the current layout. Every other tensor loads unchanged. The converted file is
`water_ccsd_june_projected.pt` (scratchpad copy; the original is untouched).

Measured on every 4th training frame, on the Mac in float64:

| model | rotation test, 768 atoms (dE, max dF) | bulk E / F RMSE | cluster E / F RMSE |
|---|---|---|---|
| June, as trained (scale reinstated) | 3.7e-2 eV, 4.0e-2 eV/Å | 5.47 meV/atom, 0.1271 eV/Å | 12.33 meV/atom, 0.0635 eV/Å |
| projected (benchmarked) | 7.6e-6 eV, 6.3e-5 eV/Å | 5.49 meV/atom, 0.1271 eV/Å | 12.15 meV/atom, 0.0628 eV/Å |

The projection costs no accuracy and restores the symmetry. These RMSEs include training frames, so they are
not a test-set error. This benchmark claims nothing about water accuracy.

## Pre-registered (2026-11-23, written before any run)

System: liquid water, 11664 atoms (the 3x3x3 replica of `water.lammps-data` used in the cost test). The package
`w1_water` is exported with the same flags and capacities as `d416_water`: float32 model, float64 energy sum.

1. Force check, step 0, Kokkos style vs CPU style: max |dF| <= 1e-5 eV/Å, and |dE| <= 1e-4 eV for the whole cell.
2. Timing on an idle pc38: the `h2h.sh` protocol (30 warm-up steps, 100 timed steps, 3 repeats), frozen positions,
   CPU style and Kokkos. Expected to equal the untrained-H/O cost test within 2%, since the cost does not depend on
   the weights. A larger difference is a finding to explain, not a pass.
3. NVE: velocities from 300 K, seed 1428, zero momentum. dt 0.5 fs and 0.25 fs, 10 ps each, the first 1 ps
   discarded. Scored with `../benchmark_conservation/analyse_nve.py`'s measures. Criteria for TRACE Kokkos:
   - W1, stability: both runs complete, with no lost atoms and 0 dangerous neighbour builds.
   - W3: fluctuation(0.5 fs) / fluctuation(0.25 fs) between 2 and 8.
   - W4: |drift(0.25 fs)| <= |drift(0.5 fs)| + 2 SE.
   - W5: Kokkos and CPU style (0.5 fs) drifts agree within 2 SE.
4. Two GPUs (pc10 + pc38) vs one GPU, step 0: |dE| <= 1e-4 eV, max |dF| <= 1e-5 eV/Å. This runs only if pc10 is
   reachable; it is not a timing run.

## Results (2026-11-23 05:53-06:09 GMT, pc38; GPU idle in every timing run)

Logs in `logs/`, without the model and package files.

### 1. Force check: PASS

At step 0, 11664 atoms, Kokkos vs CPU style:
- forces: max |dF| = 1.9e-6 eV/Å, rms 3.3e-7, for a largest force of 3.20 eV/Å (6e-7 relative);
- energy: |dE| = 2.1e-5 eV for the whole cell.

### 2. Timing: PASS

ms per step, median of 3 interleaved repeats, `apps:[]` in every run:

| package | TRACE Kokkos | TRACE CPU style |
|---|---:|---:|
| `w1_water` (water-trained) | 10.27 (range 0.01) | 10.48 (0.02) |
| `d416_water` (untrained H/O, the earlier cost test) | 10.27 (0.03) | 10.64 (0.11) |

- The trained weights cost the same as the untrained ones (Kokkos identical, CPU style 1.5% apart), so the
  earlier cost test stands.
- Against `../benchmark_timing_pc38/` (Kokkos 10.10 ms with `d416_water`), the same package is 1.7% slower
  today. CPU load was 2.0-2.4 against 0.85-2.25 then; that is a possible cause, not a checked one.

### 3. NVE: PASS, W1-W5

`analyse_water_nve.py`, output `analyse_water_nve.out`. Drift +- SE in micro-eV/atom/ns, fluctuation in
micro-eV/atom, first 1 ps discarded:

| run | drift | fluctuation | <T> (K) |
|---|---:|---:|---:|
| Kokkos 0.5 fs | +187 +- 136 | 2.80 | 265.6 |
| Kokkos 0.25 fs | +61 +- 26 | 0.61 | 266.7 |
| CPU style 0.5 fs | +409 +- 129 | 3.05 | 265.2 |

- W1: all three runs completed, with 0 dangerous builds and no lost atoms.
- W3: fluctuation ratio 4.62.
- W4: the drift does not grow at the smaller dt.
- W5: Kokkos and CPU style agree within 2 SE (difference 222, 2 SE = 375).
- All four still pass with 2 ps or 5 ps discarded (ratio 4.83 and 4.26).

Reading the numbers:
- Unlike CsPbI3, water has a resolved positive drift at 0.5 fs (CPU style 3.2 SE; Kokkos 1.4 SE). It is about
  0.2-0.4 meV/atom/ns.
- It falls about 3x when dt is halved (187 to 61) while the fluctuation falls 4.6x. Both scale with dt like the
  integrator's error, which is the expected behaviour for O-H stretches (period about 9 fs) at 0.5 fs. A round-off
  drift would not shrink with dt.
- **Correction (2026-11-24):** two reruns of the same 0.5 fs Kokkos run gave +444 +- 168 (seed 1428) and +503 +- 151
  (seed 2718), so the +187 above is the low end of the run-to-run spread. The "falls about 3x" below rests on that
  one low run and is not established (`../tier5_symmetric_cg/README.md`, section D).
- 10 ps is short. The SEs are 30-75% of the drifts, so the dt scaling of the drift is indicative only. The
  fluctuation ratio, the pre-registered test, is well resolved.
- The temperature settles at about 266 K from a 300 K start: kinetic energy moves into the potential energy of
  a structure that starts near a minimum. The value is the same in all three runs.

### 4. Two GPUs: PASS (2026-11-23 13:40 GMT)

The user asked for it on 2026-11-23 ("run the 2-GPU water correctness check now"). pc10's GPU was shared with
another user's job, so no timing was taken. Step 0, 11664 atoms, `w1_water`, Kokkos; `score_water_multigpu.py`
on `logs/mg/` (output `score_water_multigpu.out`), against 1 rank on 1 GPU (pc38):

| run | |dE| (eV, whole cell) | max |dF| (eV/Å) | |dP|/|P| |
|---|---:|---:|---:|
| 2 ranks, one GPU (pc38) | 6.3e-6 | 1.8e-6 | 1.1e-7 |
| pc10 + pc38, one rank each | 2.6e-5 | 1.9e-6 | 7.5e-8 |

- Both meet the bars, 1e-4 eV and 1e-5 eV/Å. The force differences are the size of the Kokkos-vs-CPU round-off
  on one GPU (1.9e-6 eV/Å, section 1).
- Rank placement (`logs/mg/where.C`): rank 0 on phy-tcm-pc10 and rank 1 on phy-tcm-pc38.
- The work was split: the ranks owned 5823 and 5841 atoms, with about 9460 ghost atoms each. That is within the
  package capacity of 28672 atoms.
