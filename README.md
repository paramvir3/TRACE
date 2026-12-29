# TRACE: Transformer Atomic Cluster Expansion

[![arXiv](https://img.shields.io/badge/arXiv-2607.25652-b31b1b.svg)](https://arxiv.org/abs/2607.25652)

TRACE is an equivariant machine-learning interatomic potential. Strictly local attention over neighbour sets is
built on Atomic Cluster Expansion (ACE) descriptors. The model predicts one total energy. Forces and stress are its
exact derivatives, so molecular dynamics conserves energy. TRACE-Electrostatics adds long-range electrostatics,
polarisation, charge transfer and redox to the same model.

> **Research software.** Validate a checkpoint on your own structures, equations of state, phonons and MD stability
> before you draw scientific conclusions from it.

## What is in this repository

| package | what it does | runs in |
|---|---|---|
| `transformers_ace` | the TRACE potential: training, ASE calculator, export for LAMMPS | Python (CPU, GPU) |
| LAMMPS pair styles (`lammps/pair_style`) | `transformers_ace/aot/kk` (Kokkos, fastest), `transformers_ace/aot`, `transformers_ace` (TorchScript) | LAMMPS, one or many GPUs |
| `trace_electrostatics` | long-range electrostatics, induced dipoles, charge transfer (split charges) | Python (ASE) |
| `trace_redox` | integer charge states and electron transfer (redox) | Python (ASE) |

## Key results

**Speed: LAMMPS on one NVIDIA H100** (CsPbI3, NVE at 2 fs, `transformers_ace/aot/kk`, median of 5 runs):

| atoms | ms/step | ns/day | µs/atom/step | GPU memory |
|---:|---:|---:|---:|---:|
| 10,240 | 2.13 | 81.3 | 0.21 | 0.8 GiB |
| 102,400 | 16.2 | 10.7 | 0.16 | 1.9 GiB |
| 819,200 | 124 | 1.40 | 0.15 | 10.2 GiB |
| 3,276,800 | 496 | 0.35 | 0.15 | 38.5 GiB |
| 6,553,600 (largest that fits) | 994 | 0.17 | 0.15 | 78.1 GiB |

- **Scaling and speed-up:** linear above 400k atoms. The 6.55M-atom row is a single run. This is 10–15× faster than
  the earlier code on an H100.
- **Accuracy:** forces agree with the float64 training model to 8e-6 eV/Å. Energy drift over the 100 timed steps is
  at most 2e-8.
- **Two GPUs:** 1.6× faster than one at 50k atoms.

Full tables, method and raw data: [docs/GPU.md](docs/GPU.md) and
[the H100 benchmark](experiments/inference_speed_2026-11-19/h100_2026-11-28).

**Accuracy: TRACE-Electrostatics on the 4G-HDNNP charge-transfer sets.** Ko et al., *Nat. Commun.* **12**, 398
(2021). Force RMSE in eV/Å on held-out test sets:

| | Ag₃± | NaCl | C₁₀H₂/C₁₀H₃⁺ |
|---|---:|---:|---:|
| 4G-HDNNP | 0.031 | 0.0329 | 0.0757 |
| best PFN NequIP variant | 0.0204 | 0.0104 | 0.0495 |
| TRACE (local) | 1.892 | 0.0553 | 0.0805 |
| **TRACE-Electrostatics** | **0.0159** | **0.0068** | **0.0356** |

- **Cluster sets:** lowest force error on all three, and the NaCl charge-transfer shift is 0.104 Å (DFT 0.107).
  One seed per set.
- **MgO phonons:** they match PBE with LO–TO splitting from the model's own Born charges. The path RMS is 8.5–8.8
  cm⁻¹, and all 7 pre-registered criteria pass on both seeds.
- **Limitation:** on Au₂/MgO(001), no model yet passes every criterion on both seeds.

Tables for Au₂/MgO and MgO phonons, and the limitations: [overview](docs/electrostatics/OVERVIEW.md). All results,
failures included: [BENCHMARKS.md](docs/electrostatics/BENCHMARKS.md).

## Install

Python 3.10–3.13. This installs all four packages:

```bash
git clone https://github.com/paramvir3/TRACE.git
cd TRACE
./install.sh                 # creates .venv with the pinned dependencies
source .venv/bin/activate
pytest tests/ -q
```

To install by hand, or for Apple Silicon and GPU details, see [docs/INSTALL.md](docs/INSTALL.md).

## Quick start

### 1. Train a model

The training data are an extended-XYZ file (ASE-readable) with energies, forces and periodic cells; stress is
optional.

```bash
cp configs/cspbi3.yaml my_training.yaml      # edit the data paths
python train.py --config my_training.yaml
```

This writes `model.pt` (the best validation checkpoint), `model_last.pt` and training curves in `plots/`.
Options are described in [docs/TRAINING.md](docs/TRAINING.md).

On several GPUs of one machine, run one process per GPU:

```bash
torchrun --nproc_per_node=2 train.py --config my_training.yaml
```

The config needs `batched_graphs: true` and a `grad_accum_steps` that is a multiple of the number of GPUs. Two A100s
train 1.8–1.9× as fast as one. See "Several GPUs" in [docs/TRAINING.md](docs/TRAINING.md).

### 2. Use it from Python (ASE)

```python
from ase.io import read
from transformers_ace import TransformersACECalculator

atoms = read("POSCAR")
atoms.calc = TransformersACECalculator("model.pt", device="cpu")   # or "cuda"
print(atoms.get_potential_energy(), atoms.get_forces(), atoms.get_stress())
```

### 3. Run MD in LAMMPS on a GPU

Export the model to a compiled package. The capacities must cover each GPU's own atoms plus its ghost atoms, and its
edges within the cutoff. The values below fit the 10,240-atom CsPbI3 cell on one GPU. If they are too small, LAMMPS
stops and prints the count it needs. `experiments/inference_speed_2026-11-19/h100_2026-11-28/capacities.py` computes
them for a replicated cell.

```bash
python -m transformers_ace.aot_deploy --checkpoint model.pt --output model.pt2 --type-map Cs Pb I \
  --max-atoms 18432 --max-edges 217088 --device cuda \
  --dense-node-maps --spline-knots 1024 --fuse-edges --generated-cg --fused-node-chain --fused-attention \
  --symmetric-cg --merged-value-out --cg-strategy auto --fused-softmax
```

Build LAMMPS with the TRACE pair styles and Kokkos. The example targets an H100 (compute capability 9.0); for another
GPU change `CUDAARCHS`, `Kokkos_ARCH_*` and `CMAKE_CUDA_ARCHITECTURES`. `patch_lammps.sh` prints any further
settings a CUDA host needs.

```bash
git clone --depth 1 --branch stable_30Sep2026_update1 https://github.com/lammps/lammps.git   # next to TRACE/
(cd TRACE/lammps/pair_style && ./patch_lammps.sh ../../../lammps)
cd lammps
export CUDAARCHS=90 CUDACXX=$(which nvcc)
cmake -S cmake -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_MPI=on -DBUILD_OMP=on \
  -DPKG_KOKKOS=on -DKokkos_ENABLE_CUDA=on -DKokkos_ENABLE_OPENMP=on -DKokkos_ARCH_HOPPER90=on \
  -DCMAKE_CUDA_ARCHITECTURES=90 -DCMAKE_CXX_COMPILER=$PWD/lib/kokkos/bin/nvcc_wrapper \
  -DCMAKE_PREFIX_PATH=$(python -c 'import torch; print(torch.utils.cmake_prefix_path)') -DMKL_INCLUDE_DIR=/usr/include
cmake --build build -j --target lmp
```

In the LAMMPS input:

```lammps
pair_style  transformers_ace/aot
pair_coeff  * * model.pt2 Cs Pb I
```

Then run it:

```bash
mpirun -np 1 lammps/build/lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -in in.lammps
```

For several GPUs, use one MPI rank per GPU and a package sized for one rank. Export options, multi-GPU settings and
PLUMED are covered in [docs/GPU.md](docs/GPU.md) and [docs/LAMMPS.md](docs/LAMMPS.md).

<!-- BEGIN TRACE-Electrostatics release block -->
### 4. Electrostatics and redox

Add an `electrostatics:` block to an ordinary training config. A structure's net charge goes in
`atoms.info['charge']`.

```yaml
electrostatics:
  enabled: true                 # the model then runs in float64
  config:
    bond_screening: [2.0, 2.8]
  heads:
    bond_hardness_law: two_level
```

For integer charge states and redox, start from the released model's config:
[`AuMgO_twosite_bf055_e1kw_bondlaw_r5_s43.yaml`](experiments/benchmarks_4g/configs/AuMgO_twosite_bf055_e1kw_bondlaw_r5_s43.yaml).
Using a released checkpoint is the same calculator as above:

```python
from ase.build import bulk
from transformers_ace import TransformersACECalculator

atoms = bulk("MgO", "rocksalt", a=4.2557, cubic=True).repeat(2)
atoms.info["charge"] = 0.0
atoms.calc = TransformersACECalculator("AuMgO_twosite_bf055_e1kw_bondlaw_r5_s43.pt", device="cpu")
print(atoms.get_potential_energy())
```

Checkpoints: [release v0.1](https://github.com/paramvir3/TRACE/releases/tag/trace-electrostatics-v0.1). The
electrostatics models run in ASE only; there is no LAMMPS export yet. The equations, the full guide and the
benchmark reproduction are in [TRACE_ELECTROSTATICS.md](TRACE_ELECTROSTATICS.md); the model, results tables and
limitations in one page: [docs/electrostatics/OVERVIEW.md](docs/electrostatics/OVERVIEW.md).
<!-- END TRACE-Electrostatics release block -->

## Documentation

| topic | where |
|---|---|
| installation | [docs/INSTALL.md](docs/INSTALL.md) |
| training options, multi-GPU training | [docs/TRAINING.md](docs/TRAINING.md) |
| architecture | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/TRACE_V3.md](docs/TRACE_V3.md) (experimental v3), [docs/TRACE_V5.md](docs/TRACE_V5.md) (experimental v5: attention inside the ACE density) |
| GPU performance, AOT and Kokkos, multi-GPU | [docs/GPU.md](docs/GPU.md) |
| LAMMPS and PLUMED | [docs/LAMMPS.md](docs/LAMMPS.md) |
| CsPbI3 phase test | [docs/CSPBI3_TEST.md](docs/CSPBI3_TEST.md) |
| electrostatics and redox | [TRACE_ELECTROSTATICS.md](TRACE_ELECTROSTATICS.md), [overview](docs/electrostatics/OVERVIEW.md), [user guide](docs/electrostatics.md), [benchmarks](docs/electrostatics/BENCHMARKS.md) |

## Branches

- `main`: the current code.
- `CPU`: the published TRACE-v2 release, unchanged. Use it to reproduce the manuscript exactly.

Later code changed the model: the layer scale is now one value per irrep copy. So results from `CPU` and `main` are
not interchangeable.

The Python package is `transformers_ace`; `flashace` is kept as an alias for old scripts and checkpoints.

## Citation

```bibtex
@misc{ahlawat2026trace,
  title         = {Transformer Atomic Cluster Expansion: TRACE},
  author        = {Ahlawat, Paramvir},
  year          = {2026},
  eprint        = {2607.25652},
  archivePrefix = {arXiv},
  primaryClass  = {cond-mat.mtrl-sci},
  doi           = {10.48550/arXiv.2607.25652},
  url           = {https://arxiv.org/abs/2607.25652}
}
@book{Varshalovich,
  author  = {Varshalovich, D. A. and Moskalev, A. N. and Khersonskii, V. K.},
  title   = {Quantum Theory of Angular Momentum: Irreducible Tensors, Spherical Harmonics, Vector Coupling Coefficients, 3nj Symbols}
}
```

TRACE was developed with assistance from OpenAI Codex. Licence: [MIT](LICENSE).
