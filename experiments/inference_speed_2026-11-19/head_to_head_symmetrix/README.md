# Head-to-head: TRACE (`transformers_ace/aot`, T1-T6) vs Symmetrix-MACE, same GPU, same LAMMPS (2026-11-19)

- tcm-pc10, NVIDIA GeForce RTX 5060 Ti 16 GB, single GPU, single process. LAMMPS 30 Sep 2026 for both:
  - TRACE: `/home/bp443/pa483/lammps-trace/build-aot` (non-Kokkos build; pair style on the host, model on the GPU).
  - Symmetrix: `/home/bp443/pa483/symmetrix-h2h/lammps-sym/build-kk` (Kokkos 5.2.1 CUDA, sm_120), Symmetrix
    `202af15` (VERSION 0.3.0), `-k on g 1 -sf kk -pk kokkos newton on neigh half`. One local patch: two
    `.template get<...>()` keywords nvcc 13.4 requires (`symmetrix_nvcc13_template_keyword.patch`; no behaviour change).
- Models: TRACE `model_h100.pt` (CsPbI3; 1 layer, 64 channels, 131,877 parameters). MACE-MP-0b3 medium (2 layers,
  128 channels, L_max 1, 9,063,204 parameters; sha256 in `versions.txt`), extracted with Symmetrix's own tool
  (default splines) for Cs Pb I and for H O. Both 6 A cutoff, 1 A skin.
- Inputs (`in.cspbi3`, `in.water`): the same file for both codes. `atom_modify map yes` added for Symmetrix's
  requirement (both codes run it). CsPbI3: data.NVT (10,240 atoms) and 2x1x1 (20,480), NVE 400 K, 2 fs, 30 warm-up +
  100 timed steps. Water: 3x3x3 replica of water.lammps-data (11,664 atoms), frozen positions (no integrator), 30 + 100
  steps: TRACE has no water-trained model, so its water run uses the CsPbI3 network with type map H O (timing only;
  its energies are not physical).
- Timing: LAMMPS loop time of the 100 timed steps.

| system | TRACE ms/step | Symmetrix float32 | Symmetrix float32-mixed | Symmetrix faster by |
|---|---:|---:|---:|---:|
| CsPbI3 10,240 | 20.21 | 12.06 | 10.56 | 1.68x / 1.91x |
| CsPbI3 20,480 | 39.80 | 23.55 | 21.18 | 1.69x / 1.88x |
| water 11,664 (frozen) | 50.32 | 33.57 | 28.59 | 1.50x / 1.76x |

Checks: neighbour lists equal (water 1,733,400 pairs within 7 A for both; CsPbI3 292,084 vs 292,604, the two potentials
move the atoms differently); Symmetrix NVE conserves total energy to 0.01 eV; temperatures physical.
