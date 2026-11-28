# Reproducing the H100 benchmark (2026-11-28)

Everything here was run with the scripts in this folder, in this order, on one NVIDIA H100 PCIe 80 GB
(vast.ai container, Ubuntu 24.04, driver 610.57.04, CUDA 13.3 toolkit). The raw outputs are in `logs/`; the tables
are recomputed from them by `collect.py`.

## 1. Inputs

| file | sha256 | where |
|---|---|---|
| `data.NVT` (CsPbI3, 10,240 atoms) | `97ce437ee14b358a0279c2dc17f5a84aed4f302afcf155c17d59347a8246a4b7` | data bundle |
| `water.lammps-data` (432 atoms) | `26fa35604e3d7fbfa205e712f886e198db74f87f33698f5dba134ddc8fd3abbd` | data bundle |
| `model_h100.pt` (CsPbI3 checkpoint) | `986d196472ca20d7dfbecc53555eee9a348dc4d42e0650942ff22c5e41bd446a` | data bundle |
| `water_ccsd_june_projected.pt` (water checkpoint) | `73c8a5f0fdc2f25e62ef83088f20130bf77691063c1472f97a0c29c1363ec872` | data bundle |
| float64 references (10 structures) | `../tier5_symmetric_cg/logs/e2e_mg/e2e_*/` (`*.ref.npz`, `cases.json`; the `.data` structures are in the data bundle); the H100 runs of them are in `logs/e2e/` | this repository |

Checkpoints and `.pt2` packages are not in git (`.gitignore`: `*.pt`, `*.pt2`); they are in the data bundle with the
checksums listed in `logs/logs/sha256_inputs_packages.txt` (and `logs/logs/sha256_lmp.txt` for the two LAMMPS binaries). The `.pt2` packages are compiled for sm_90 and torch 2.11.0+cu128; on any
other GPU or torch, re-export them (step 4) rather than reuse them.

## 2. Software

- Code: this repository at commit `64672f8` (`git archive` of it was unpacked on the H100 as `/root/trace-h100/src`).
- Python 3.12 venv with exactly the packages in `logs/out/env_pip_freeze.txt` (torch 2.11.0+cu128, triton 3.6.0,
  e3nn 0.6.0, numpy 2.5.3, ase 3.29.0):
  `pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r env_pip_freeze.txt`
- Open MPI 4.1.6 (`apt install openmpi-bin libopenmpi-dev`).
- LAMMPS `stable_30Sep2026_update1` (commit 098ffde) with this repository's pair styles: `build_lammps.sh`
  (both binaries; Kokkos CUDA `HOPPER90` + OpenMP; MPI; MANYBODY, MC). For another GPU change `Kokkos_ARCH_*` and
  `CMAKE_CUDA_ARCHITECTURES`.

## 3. Two container pitfalls (both hit on 2026-11-28)

- **mpirun waits ~120 s at start-up.** Open MPI's hwloc probes X displays; on this vast.ai image display :6 is TCP
  port 6006, the instance's caddy proxy, which accepts and never answers. `export HWLOC_COMPONENTS=-gl` (in `env.sh`)
  removes the probe (start-up 0.37 s). It affects start-up only, not any measured time.
- **TorchScript model exported on the CPU fails on the GPU** ("Expected all tensors to be on the same device").
  Export it with `--device cuda` (`export_all.sh` does).

## 4. Order of the runs

All paths assume `/root/trace-h100` with `kit/` = this folder, `inputs/`, `src/`, `pkg/`, `out/`, `logs/`, `e2e/`.

1. GPU kernel tests (G1): `pytest tests/test_fused_{cg,edges,softmax,attention,node_chain}_gpu.py tests/test_generated_cg_gpu.py`.
2. Exports: `bash kit/export_all.sh` (capacities from `capacities.py`; every export runs its own energy, force and
   virial verification).
3. Gate (G2, G3): `bash kit/gate.sh`.
4. Timing: `bash kit/bench.sh "<systems>"` (rounds 1-2), then `REPS="3 4 5" TS_LARGE="" bash kit/bench2.sh "<systems>"`
   (rounds 3-5, which leave out TorchScript above 102,400 atoms after it ran out of memory in rounds 1-2), then
   `bash kit/extra.sh "cs10k:aot cs10k:ts cs41k:aot"` (rounds 6-10 for the cells whose spread exceeded 3%).
5. Tables: `python collect.py logs/out` (writes the tables of `results_tables.md`).

## 5. What a reproduction should match

The pass bars are pre-registered in `README.md`. Timings depend on the GPU's form factor and clocks (recorded per
run); correctness results (G1-G3, S1) should hold on any GPU to float32 round-off.
