# Transformers-ACE 

Transformers-ACE is a research implementation of local equivariant transformer
potentials built on Atomic Cluster Expansion (ACE) descriptors. It predicts a
single invariant total energy; forces and stresses are obtained by exact energy
derivatives so they remain conservative and suitable for molecular dynamics.

The model combines:

- periodic-correct local neighbor geometry;
- C2-cutoff radial functions, spherical harmonics, and learned body-order-two
  through body-order-four Clebsch-Gordan density contractions;
- strictly local neighbor-set attention with invariant weights and equivariant
  geometric values; updated hidden states are never sent between atom centers;
- energy-derived forces and symmetric stress;
- automatic train/validation plots for energy, force, stress, and total loss.

TRACE v3 is available as an experimental, separately versioned architecture. It
uses fixed ACE edge and body-order moment tokens with tensorial center-to-
environment cross-attention; it does not propagate updated atomic states. See
[docs/TRACE_V3.md](docs/TRACE_V3.md) and the supplied CsPbI3 and water
configurations under `configs/`.

> **Research status:** This is experimental research software. Validate a
> checkpoint against independent structures, equations of state, phonons, and
> molecular-dynamics stability before using it for scientific conclusions.

## Branches

| branch | contents | use it to |
|---|---|---|
| `CPU` | the published TRACE-v2 release, unchanged | reproduce the results in the manuscript exactly |
| `GPU` | CPU plus the CUDA/AOT deployment path and the corrected model | run new work, GPU MD, and current development |

`CPU` is preserved verbatim so every published number stays reproducible. `GPU`
carries corrections that **change the numbers**, so results from the two
branches are not interchangeable. In particular the layer-scale parameter was
tightened from one value per irrep *component* to one per irrep *copy*, which
makes a rotationally inconsistent state unrepresentable rather than merely
averaged away at inference; the checkpoints under `training/` on `GPU` are
retrained accordingly and are **not** the ones behind the published free-energy
results. Use `CPU` for reproduction, `GPU` for new science.

## Install

Python 3.10-3.13 and the stable e3nn 0.6 series are supported. Full download,
virtual-environment, Apple Silicon, and optional accelerator instructions are in
[docs/INSTALL.md](docs/INSTALL.md).

```bash
git clone https://github.com/paramvir3/TRACE.git
cd TRACE
./install.sh
source .venv/bin/activate
pytest tests/ -q
```

`install.sh` selects an interpreter, creates `.venv`, installs the pinned
dependency set and the package in editable mode, then verifies the result. It is
safe to re-run.

To install by hand instead:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
python -m pip install --no-deps -e .

python -c "import torch, e3nn; print(torch.__version__, e3nn.__version__)"
```

`--no-deps` on the final step keeps the pins in `requirements.txt` intact;
without it pip may resolve looser floors from `setup.py` and silently upgrade
`e3nn` or `torch`. A checkpoint trained under one e3nn series does not reproduce
the same energies under another.

The canonical Python API is `transformers_ace`. The original `flashace` import
is retained so existing scripts and `.pt` checkpoints continue to work.

## Train

Prepare an ASE-readable extended XYZ trajectory containing energies, forces,
periodic cells, and optionally stresses. Copy and edit the example configuration:

```bash
cp configs/cspbi3.yaml my_training.yaml
python train.py --config my_training.yaml
```

To train the v3 research architecture on the supplied local data:

```bash
python train.py --config configs/trace_v3_cspbi3.yaml
python train.py --config configs/trace_v3_water_ccsd.yaml
```

Training saves the configured `.pt` checkpoint. By default it also writes:

```text
plots/training_curves.png
plots/training_history.csv
```

`model.pt` is the best validation checkpoint after the stress-weight ramp;
`model_last.pt` records the final epoch. The supplied CsPbI3 configuration uses
a deterministic blocked trajectory split so adjacent frames are not scattered
between training and validation. Set `optimizer: "muon"` in the YAML to use
Muon on transformer hidden matrices with auxiliary AdamW for embeddings,
readout layers, radial/tensor-product support weights, biases, normalization
weights, and other non-hidden parameters.

Muon uses `muon_ns_dtype: "auto"` by default: Newton--Schulz arithmetic stays
at the model precision on CPU and uses BF16 on CUDA hardware that supports it,
matching the reference Muon throughput path. Set `muon_ns_dtype: "float32"`
when an exactly FP32 optimizer trajectory is required.

## ASE Calculator

```python
from ase.io import read
from transformers_ace import TransformersACECalculator

atoms = read("POSCAR")
atoms.calc = TransformersACECalculator("model.pt", device="cpu")

energy = atoms.get_potential_energy()
forces = atoms.get_forces()
stress = atoms.get_stress()
```

## CsPbI3 Test

Five periodic CsPbI3 polymorph structures and scripts for phase energies and
geometry optimization are included under `tests/cspbi3`. See
[docs/CSPBI3_TEST.md](docs/CSPBI3_TEST.md) for the complete workflow.

```bash
python tests/cspbi3/evaluate_phases.py \
  --model /absolute/path/to/model.pt \
  --device cpu \
  --reference minimum
```

## LAMMPS and PLUMED

Native LAMMPS support is included for rare-event workflow testing. Export a
checkpoint to TorchScript, patch/build LAMMPS with `pair_style transformers_ace`,
and attach PLUMED as a normal LAMMPS fix. See [docs/LAMMPS.md](docs/LAMMPS.md).
The working CsPbI3 standalone LAMMPS smoke test is in
[`tests/run_lammps`](tests/run_lammps).

### GPU performance and scaling

Measured on one NVIDIA H100 PCIe 80 GB (2026-11-28; driver 610.57.04, torch 2.11.0+cu128, LAMMPS
`stable_30Sep2026_update1` with Kokkos `HOPPER90`, code `64672f8`). CsPbI3, NVE from 400 K, 2 fs timestep, float32
forces (energy summed in float64). All three pair styles run the **same checkpoint**:
- `transformers_ace/aot/kk`: the Kokkos style (neighbour list, cutoff filter and forces on the GPU);
- `transformers_ace/aot`: the ahead-of-time compiled `.pt2` package with the host-side neighbour list;
- `transformers_ace`: the TorchScript path.

Median of 5 interleaved repeats of 100 MD steps (10 where the spread exceeded 3%), after 30 warm-up steps. The
packages use the export flags listed under the Kokkos section below.

| atoms | `aot/kk` ms/step | `aot` ms/step | `transformers_ace` ms/step | `aot/kk` us/atom/step | `aot/kk` ns/day | `aot/kk` GPU memory |
|---:|---:|---:|---:|---:|---:|---:|
| 10,240 | 2.125 | 2.694 | 55.38 | 0.208 | 81.3 | 0.75 GiB |
| 20,480 | 3.635 | 4.694 | 97.85 | 0.178 | 47.5 | 0.87 GiB |
| 40,960 | 6.783 | 9.585 | 183.9 | 0.166 | 25.5 | 1.10 GiB |
| 102,400 | 16.20 | 23.68 | 443.1 | 0.158 | 10.7 | 1.86 GiB |
| 204,800 | 31.61 | 46.58 | out of memory | 0.154 | 5.47 | 3.06 GiB |
| 409,600 | 62.09 | 91.70 | out of memory | 0.152 | 2.78 | 5.43 GiB |
| 819,200 | 123.7 | 184.6 | out of memory | 0.151 | 1.40 | 10.2 GiB |
| 1,638,400 | 247.6 | 372.6 | out of memory | 0.151 | 0.698 | 19.6 GiB |
| 3,276,800 | 496.1 | 744.9 | out of memory | 0.151 | 0.348 | 38.5 GiB |

- **Scaling.** The cost per atom falls from 0.208 us at 10k atoms to a constant 0.151 us from 400k on: linear
  scaling up to 3.3M atoms on one GPU. Repeats of `aot/kk` agree within 2.2% (within 0.5% from 40,960 atoms).
- **Size limit: 6,553,600 atoms on one 80 GB H100, measured.** `aot/kk` runs it at 994.5 ms/step (0.152 us/atom/step)
  in 78.1 of 79.2 GiB; at step 0 its energy and its sum of |F|^2 equal 640 times those of the 10,240-atom cell to
  6.5e-12 and 1.2e-9. Memory is 12.3 KiB per atom for these slab cells; 10M atoms need two GPUs. TorchScript runs out
  of memory from 204,800 atoms on (it requests a single block of 26 GiB there, doubling with the system).
- **Where the time goes.** With `aot/kk` the model is 96.5-99.7% of the step. `aot` spends 10-19% building the
  neighbour list on the host, the main reason it is about 1.5x slower at large sizes.
- **Correctness on this GPU.**
  - LAMMPS `run 0` against the float64 training model, 10 structures, both compiled styles: worst force error
    7.8e-6 eV/A, energy 1.1e-6 eV/atom, pressure 7.4e-6 relative.
  - At every size the step-0 energy equals n times that of the 10,240-atom cell to 4.6e-10 relative, the resolution
    of the printed digits (bar 1e-6). This tests the large packages directly.
  - The three styles agree at step 0 to the printed digits. Energy drift over the timed steps is at most 2.1e-8
    relative.
- **Against the earlier H100 table** (2026, older code, H100 80GB of unrecorded form factor, torch 2.12.1):
  - `aot` then: 29.25 ms/step at 10,240 atoms and 235.84 at 102,400. Now `aot` is 10.9x and 10.0x faster, and
    `aot/kk` 13.8x and 14.6x.
  - TorchScript, the same path then and now, is 1.12-1.27x *slower* here, so these gains are not from the hardware.
  - The old export failed at 153,600 atoms on 80 GB. Now 6.55M atoms export in 74.5 GiB.

Method, pre-registered criteria, every log and how to reproduce:
[`experiments/inference_speed_2026-11-19/h100_2026-11-28`](experiments/inference_speed_2026-11-19/h100_2026-11-28)
([`REPRODUCE.md`](experiments/inference_speed_2026-11-19/h100_2026-11-28/REPRODUCE.md)). The earlier H100 measurement
is kept in [`tests/run_lammps/benchmark_aot/results_h100`](tests/run_lammps/benchmark_aot/results_h100).

### Kokkos pair style: speed, energy conservation, multi-GPU

`pair_style transformers_ace/aot/kk` keeps the neighbour list, the cutoff filter and the force accumulation on the
GPU; only the energy and the virial return to the host. Run it with
`-k on g 1 -sf kk -pk kokkos newton on neigh half`. The deployed model sums the total energy in float64; forces and
virial are float32.

Measured on one idle NVIDIA RTX 5060 Ti (16 GB), LAMMPS with Kokkos 5.2.1, libtorch 2.11. CsPbI3 uses the checkpoint
above. Water uses the v2 water model trained on `training_examples/water_ccsd`, which has the same architecture
(1 layer, 64 channels, r_max 6 Å). Its attention layer scale was projected onto the equivariant per-irrep layout,
which leaves its accuracy unchanged. Median of 3 repeats of 100 MD steps (2026-11-24), with packages exported with
`--dense-node-maps --spline-knots 1024 --fuse-edges --generated-cg --fused-node-chain --fused-attention
--symmetric-cg --merged-value-out --cg-strategy auto --fused-softmax`:

| system | atoms | `transformers_ace/aot/kk` | `transformers_ace/aot` | us/atom/step (kk) | ns/day (kk) |
|---|---:|---:|---:|---:|---:|
| CsPbI3 | 10,240 | 3.25 ms/step | 3.95 ms/step | 0.32 | 53.2 at 2 fs |
| CsPbI3 | 20,480 | 6.38 ms/step | 7.75 ms/step | 0.31 | 27.1 at 2 fs |
| liquid water | 11,664 | 8.74 ms/step | 9.62 ms/step | 0.75 | 4.9 at 0.5 fs |

Since the first measurements (2026-11-21/23: 4.03, 7.85 and 10.27 ms/step with Kokkos) five exact changes were
added:
- a symmetric form of the first Clebsch-Gordan product;
- the attention's value and output maps folded into one matrix;
- the cheapest evaluation order per path in the Clebsch-Gordan kernels;
- the attention's cutoff softmax as fused kernels with a hand-written backward;
- in the Kokkos style, the per-step cutoff filter as one scan kernel.

The edge-vector fix below, which costs 0.6-0.7% with Kokkos, is also included. The current times are 19% lower on
CsPbI3 and 15% lower on water.

At the same 6 Å cutoff, water costs 2.4x more per atom than CsPbI3. It also has 5.2x more neighbours per atom
within the 7 Å list (cutoff plus 1 Å skin): 148.6 against 28.6, from the LAMMPS logs. So the cost per atom grows much
less than the neighbour count.

- **Forces.** The Kokkos and CPU-side styles agree to float32 round-off: max |dF| 4.2e-7 eV/Å for a largest force
  of 1.68 eV/Å on CsPbI3, and 1.9e-6 eV/Å for 3.20 eV/Å on water.
- **Energy conservation, CsPbI3.** NVE, 10,240 atoms from 400 K, 50 ps at 2 fs and at 1 fs. No drift is resolved:
  every slope is within 2 standard errors of zero, which bounds the drift below about 1 micro-eV/atom/ns. Halving
  the timestep cuts the energy fluctuation 3.8x, the dt^2 error of the integrator, so float32 round-off does not
  limit conservation.
- **Energy conservation, water.** NVE, 11,664 atoms from 300 K, 10 ps at 0.5 fs and at 0.25 fs. Halving the
  timestep cuts the energy fluctuation 4.6x (2.80 to 0.61 micro-eV/atom), the integrator's dt^2 error, so float32
  round-off does not limit the fluctuation. At 0.5 fs there is a small positive drift, 0.2-0.6 meV/atom/ns over
  repeated 10 ps runs (two seeds). Whether it shrinks at 0.25 fs is not established: the first comparison rested on
  one 0.5 fs run that repeats showed to be low.
- **Agreement with the trained model.** LAMMPS `run 0` was compared against the training code's own calculator in
  float64, for both pair styles and both packages. The structures were water (bulk and clusters) and CsPbI3 (as is
  and rattled). Worst force error: 7.4e-6 eV/Å for water and 1.4e-6 eV/Å for CsPbI3; pressure within 6.5e-6
  relative.
  - This needs the edge-vector fix of 2026-11-24. Before it, LAMMPS passed absolute positions in float32, so water's
    forces were off by up to 1.2e-4 eV/Å, and by 4.4e-4 eV/Å for a cluster 150 Å from the origin.
  - The fix costs 0.6-0.7% per step with Kokkos and up to 2.6% with the CPU-side style. It is included in the
    timings above.
- **Two GPUs.** One MPI rank on each of two machines (1 Gb/s Ethernet, MPI without GPU awareness), with packages sized
  for one rank, compared with one GPU:

  | system | atoms | 1 GPU | 2 GPUs | speed-up |
  |---|---:|---:|---:|---:|
  | CsPbI3 | 51,200 | 17.16 ms/step | 10.65 ms/step | 1.61x |
  | liquid water | 54,000 | 44.13 ms/step | 26.93 ms/step | 1.64x |

  - **Accuracy.** Two GPUs agree with the float64 training model as closely as one GPU does, in a direct check:
    - structures: CsPbI3 640 atoms (as is and rattled), six water frames, and two clusters 150 Å from the origin;
    - worst force 7.6e-6 eV/Å (one GPU: 7.4e-6), energy 1.0e-6 eV/atom, pressure 6.6e-6 relative;
    - this includes a run in which one rank held no atom.
  - **Against one GPU.** Energy, forces and the full pressure tensor at step 0 agree at 10k-54k atoms to float32
    round-off (forces <= 2.4e-6 eV/Å, pressure <= 3.8e-7 relative).
  - **NVE.** Four velocity seeds, 10-50 ps (CsPbI3) and 10-25 ps (water) at 50k atoms. Drift and fluctuation match
    one GPU for every seed: largest drift difference 0.68 SE, fluctuation ratios 0.93-1.02. CsPbI3's drift is
    −0.65 to −0.85 µeV/atom/ns over 50 ps.
  - **NPT.** 5 ps of NPT (Nose-Hoover, 1 bar) at 50k atoms follows the one-GPU run. For CsPbI3 the volume differs by
    1.7e-11 relative after 1 ps.
  - **Smaller systems** gain less, because the halo exchange is then comparable to the halved model time:
    0.94x at 10,240 CsPbI3 atoms, 1.27x at 20,480 and 1.24x for 11,664 water atoms.
  - **Settings.** Two made the difference: an Open MPI eager limit raised to 512 KB, and ghost forces returned as
    float32 (`newton off` in the input and `-pk kokkos newton off`). The speed-ups above use both. In production
    NVE, 50k atoms run 1.60x (CsPbI3) and 1.61x (water) faster than on one GPU.

The H100 table above and this RTX 5060 Ti table use the same export flags and protocol. The 5060 Ti numbers were
measured on 2026-11-24, before the review fixes of 2026-11-27, which were measured as speed-neutral on that GPU. The
H100 PCIe is 1.53x, 1.76x and 1.78x faster with `aot/kk` (CsPbI3 10,240 and 20,480 atoms, water). Method, logs and pass
criteria: [`experiments/inference_speed_2026-11-19/BENCHMARKS.md`](experiments/inference_speed_2026-11-19/BENCHMARKS.md)
and, for water, [`benchmark_water/README.md`](experiments/inference_speed_2026-11-19/benchmark_water/README.md).

### Building the AOT pair style

```bash
python -m transformers_ace.aot_deploy \
  --checkpoint training/h100_run/model_h100.pt \
  --output trace.pt2 --type-map Cs Pb I \
  --max-atoms 18432 --max-edges 217088 --device cuda

cd lammps/pair_style && ./patch_lammps.sh /path/to/lammps
```

The export verifies the compiled package against the eager model and refuses to
write one that disagrees. `patch_lammps.sh` prints the exact CMake invocation
for a CUDA host, including the three settings a stock image needs
(`CUDAARCHS`, `MKL_INCLUDE_DIR`, and a `libnvrtc.so` symlink the toolkit omits).

Shapes are fixed at compile time, so `--max-atoms` must cover local **plus
ghost** atoms and `--max-edges` the directed edges within `r_max`; the pair
style aborts with the required value rather than silently truncating. Oversizing
costs real compute, since padded edges are still evaluated.

For MPI and multi-GPU runs, use `newton on` in the LAMMPS input. The native
pair style evaluates local owned-atom energies with ghost atoms in the
neighborhood and lets LAMMPS reverse-communicate ghost force components. With
`pair_style transformers_ace device auto`, each MPI rank maps to
`local_rank % visible_gpu_count`, so a typical one-node four-GPU run is:

```bash
mpirun -np 4 /path/to/lammps/build/lmp -in in.transformers_ace
```

With the AOT Kokkos style (`transformers_ace/aot/kk`), export one package per rank:
- `--max-atoms` covers that rank's local plus ghost atoms, not the whole system;
- the package is the same for every rank.

The two-GPU runs above used one rank per GPU and ghost forces returned in float32. That needs `newton off` in the
input, which sets newton bond off too; the style refuses newton pair off with newton bond on:

```bash
mpirun -np 2 --host nodeA:1,nodeB:1 \
  --mca btl_tcp_eager_limit 524288 --mca btl_tcp_rndv_eager_limit 524288 --mca btl_tcp_max_send_size 524288 \
  /path/to/lammps/build/lmp -k on g 1 -sf kk -pk kokkos newton off neigh half -in in.trace
```

The Open MPI settings matter only over TCP (they moved the halo messages off the rendezvous protocol). With
`newton on` the runs agree to float32 round-off and are 1.6-4.8% slower (largest at 10-20k atoms).

Install PLUMED first:

```bash
brew install pkg-config

git clone https://github.com/paramvir3/plumed2.git
cd plumed2
plumed_dir="${PWD}"

./configure --enable-modules=all --prefix="${PWD}"
make -j4
make install
source "${PWD}/sourceme.sh"
export PKG_CONFIG_PATH="${plumed_dir}/lib/pkgconfig:${PKG_CONFIG_PATH}"
```

Patch and configure LAMMPS:

```bash
git clone --depth=1 https://github.com/lammps/lammps
cd lammps

cd /path/to/Transformers-ACE/lammps/pair_style
bash patch_lammps.sh /path/to/lammps

cd /path/to/lammps
mkdir -p build
cd build

cmake \
  -DCMAKE_BUILD_TYPE=Release \
  -DLAMMPS_EXCEPTIONS=yes \
  -DCMAKE_INSTALL_PREFIX="$(pwd)" \
  -DBUILD_MPI=ON \
  -DPKG_MANYBODY=yes \
  -DPKG_EXTRA-FIX=yes \
  -DPKG_EXTRA-PAIR=yes \
  -DPKG_EXTRA-DUMP=yes \
  -DPKG_MOLECULE=yes \
  -DCMAKE_PREFIX_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)');${plumed_dir}" \
  -DPKG_PLUMED=yes \
  -DPLUMED_MODE=shared \
  -DDOWNLOAD_PLUMED=no \
  ../cmake

make -j
```

```bash
python -m transformers_ace.deploy \
  --checkpoint training/model.pt \
  --output model.transformers_ace.pt \
  --type-map Cs Pb I \
  --example-structure tests/cspbi3/structures/cubic_alpha_phase.vasp
```

### PLUMED Rare-Event Example

The repository includes an explicit LAMMPS plus PLUMED biased-dynamics example
for a non-perovskite delta CsPbI3 to perovskite CsPbI3 transition:

```text
tests/run_lammps/test_plumed_cspbi3
```

It contains the LAMMPS input, PLUMED `DSFTHREE` structure-factor collective
variable, and the 640-atom CsPbI3 starting structure. The exact macOS
LAMMPS+PLUMED CMake build recipe is documented in
[docs/LAMMPS.md](docs/LAMMPS.md).

<!-- BEGIN TRACE-Electrostatics release block -->
## TRACE-Electrostatics

Long-range electrostatics, polarisation, charge transfer and integer charge states (redox) for TRACE. TRACE's
attention layers supply every per-atom and per-bond parameter. The electrostatic energy is minimised exactly, in
float64. Forces, stress, Born charges and polarisabilities are therefore exact derivatives of one energy.
Research release: [checkpoints (v0.1)](https://github.com/paramvir3/TRACE/releases/tag/trace-electrostatics-v0.1).

### Model

**Bound sector** (`trace_electrostatics`):

```
E_elec = min_m ½ mᵀ K m + cᵀ m,   m = (t, μ̂, Θ̂),   q = B diag(f) t + ρ
```

- t are split charges on bonds, B is the bond incidence matrix and f the dissociation envelope.
- μ̂ and Θ̂ are the induced dipoles and quadrupoles.
- K is the Gaussian-multipole Coulomb (Gram) matrix plus the hardness terms. It is positive definite under the
  Gaussian kernel.

**Free-charge sector** (`trace_redox`, SPEC §0). n is a configuration of integer unit charges:

```
E(n) = Σ_u ε_u(n_u) + ½ q(n)ᵀ J q(n) − ½ s(n)ᵀ K(n)⁻¹ s(n) + Σ_{u<v} O_uv(n_u, n_v)
H_nm = ± σ_nm f_nm τ_uv,      E_total = E_short + F,      F = −kT ln Tr exp(−H/kT)
```

- ε_u: the isolated-ion energies.
- O_uv: Gordon–Kim overlap and penetration, tabulated from first-principles charge-state densities.
- τ_uv: the one-electron hops.

### Benchmarks

The test sets are the 4G-HDNNP charge-transfer sets (Ko et al., *Nat. Commun.* **12**, 398 (2021); Materials Cloud
2020.137, CC BY 4.0) and MgO phonons against PBE (Togo, NIMS MDR, CC BY 4.0).
- **Errors** are RMSE on held-out test sets.
- **PFN NequIP values** were digitised from PFN's blog figure.
- **Seeds:** the Au₂/MgO models were trained with two seeds each.

**Cluster sets, PFN training sizes.** Pooled force RMSE (eV/Å) and the NaCl charge-transfer shift (Å). One model
per system, one seed.

| | Ag₃± | NaCl | C₁₀H₂/C₁₀H₃⁺ | NaCl shift |
|---|---|---|---|---|
| DFT | | | | 0.107 |
| 4G-HDNNP | 0.031 | 0.0329 | 0.0757 | 0.109 |
| best PFN NequIP variant | 0.0204 | 0.0104 | 0.0495 | |
| TRACE (local) | 1.892 | 0.0553 | 0.0805 | 0 |
| **TRACE-Electrostatics** | **0.0159** | **0.0068** | **0.0356** | **0.104** |

**Au₂ on MgO(001), Al-doped and undoped** (Table II of Ko et al.). The dopant moves an electron onto Au₂ and flips the
preferred adsorption geometry. wet = E(wetting) − E(non-wetting), in meV. T5 = wet_d − wet_u. Each TRACE cell gives
seed 42 / seed 43.

The released model is `AuMgO_twosite_bf055_e1kw_bondlaw_r5_s43.pt` (and `_s42`) on the release page, built from
`experiments/benchmarks_4g/configs/AuMgO_twosite_bf055_e1kw_bondlaw_r5_s43.yaml`. `RedoxConfig()` defaults alone do not
build it: load the checkpoint, or train from that config.

| | wet_u | wet_d | T5 (% DFT) | test F RMSE undoped / doped (eV/Å) | Au–Au force at 2.089 Å (eV/Å) |
|---|---|---|---|---|---|
| DFT (PBE) | +928.9 | −2.7 | 100 | | +15.25 |
| 4G-HDNNP | +975.4 | −41.0 | 109.1 | | |
| **TRACE-Electrostatics** | +610.4 / +729.7 | +92.3 / −27.7 | 55.6 / 81.3 | 0.0845 / 0.1242; 0.0616 / 0.1112 | +14.25 / +15.82 |
| earlier variant ᵃ | +851.0 / +920.4 | −177.4 / −75.7 | 110.4 / 106.9 | 0.0614 / 0.0867; 0.0776 / 0.1045 | — / +6.18 |

ᵃ The same code with an older term set: no coupling bound, cluster space, Fermi band, frame-induction damping and
anchor, spin pairing, frame-pair or two-site terms. Kept for comparison; it is not the released model.

**Bulk MgO phonons against PBE.** The NAC correction uses each model's own Z* and ε∞. Force constants are on PBE's
own 4×4×4 supercell (512 atoms). There are seven pre-registered criteria (P0–P6). Same models as above, seed 42 / seed 43.

| | Z*(Mg) | ε∞ | TO / LO at Γ (cm⁻¹) | path RMS, NAC (cm⁻¹) | criteria |
|---|---|---|---|---|---|
| PBE | 1.992 | 3.235 | 373.3 / 681.3 | | |
| **TRACE-Electrostatics** | 1.950 / 1.961 | 3.334 / 3.300 | 382.1 / 669.3; 370.3 / 667.4 | 8.5 / 8.8 | 7 / 7 both |
| earlier variant ᵃ | 2.402 / 2.534 | 3.025 / 3.002 | 384.3 / 807.9; 398.7 / 851.5 | 28.9 / 53.9 | 3 / 7, 2 / 7 |

![MgO phonons of TRACE-Electrostatics against DFT (PBE), without and with NAC](docs/electrostatics/figures/mgo_phonons_vs_pbe.png)

TRACE-Electrostatics (red, dashed) against DFT (PBE, black). Without NAC (left), the top branch near Γ follows the
supercell's own interpolation, so it matches PBE only on the same 512-atom supercell. With NAC (right), the LO–TO
splitting comes from the model's own Born charges and ε∞. Made by `experiments/benchmarks_phonons/plot_release_phonons.py`.

### Verdict and limitations

- **Cluster sets:** the lowest force error of all compared models on all three sets, and the DFT charge-transfer shift
  in NaCl. Caveats: one seed, separate models, an older equation stack.
- **Au₂/MgO:** no model passes every pre-registered criterion on both seeds.
  - The released model is right on the phonons, the Au–Au repulsion and gas-phase Au₂. But wet_u is 199–319 meV low.
  - The earlier variant is right on Table II. Its phonons and its Au–Au wall fail.
  - The pooled test force error, 0.075–0.106 eV/Å from 300 training structures, has not reached 4G-HDNNP's 0.067 from
    about 4,500.
- **Charge on Au₂:** the doped Au₂ carries a full electron (−1.00 e against Hirshfeld's −0.27; Hirshfeld is
  partition-dependent).
- **Not implemented:** ASE only (no LAMMPS export with electrostatics); trained at Γ.

Every result, failures included: [BENCHMARKS.md](docs/electrostatics/BENCHMARKS.md).

### Install

TRACE-Electrostatics is part of the TRACE package. The [Install](#install) steps above also install
`trace_electrostatics` and `trace_redox`, and they need nothing beyond TRACE's own dependencies (torch, numpy, scipy).
Whether a model uses electrostatics is set by its training config, not at install time:

| | TRACE alone | TRACE-Electrostatics |
|---|---|---|
| training YAML | no `electrostatics:` block | an `electrostatics:` block with `enabled: true` |
| precision | float32 | float64 (set automatically) |
| inference | ASE, LAMMPS (TorchScript / AOT) | ASE only |

Without the block, training and inference are unchanged, so existing TRACE configs and checkpoints behave as before.

For the phonon benchmark, also install phonopy (the released numbers used phonopy 2.17.2):

```bash
python -m pip install phonopy
```

To check the installation, run the electrostatics tests:

```bash
python -m pytest tests/electrostatics tests/redox -q -p no:cacheprovider
```

### Train

Add an `electrostatics:` block to an ordinary TRACE training config, then run `python train.py --config config.yaml`.
The data are extended-XYZ files with energies and forces, as for TRACE. A structure's net charge goes in
`atoms.info['charge']` (0 if absent).

**Bound sector only.** Split-charge equilibration and induced dipoles, with no integer charge states:

```yaml
electrostatics:
  enabled: true
  config:
    bond_screening: [2.0, 2.8]      # Pauli screening of the bond hardness (SPEC 26)
  heads:
    bond_hardness_law: two_level
```

**With charge states and redox (the released model).** Add a `redox:` block under `electrostatics:`. Start from the
released model's config, which sets every option:
[`AuMgO_twosite_bf055_e1kw_bondlaw_r5_s43.yaml`](experiments/benchmarks_4g/configs/AuMgO_twosite_bf055_e1kw_bondlaw_r5_s43.yaml).
`RedoxConfig()` defaults alone build the older mean-field model, and `band_initial_factor: 0.55` must be set.

The released model was trained in two stages:
1. **Stage A:** cold start; energy weight 10; 40 epochs; learning rate 10⁻³ cosine to 5·10⁻⁵.
2. **Stage B:** warm start from stage A's best checkpoint (`make_warm_start.py`); energy weight 1000; 20 epochs;
   learning rate 10⁻⁴ cosine to 5·10⁻⁶.

The data were the 300 Au₂/MgO slabs of the 4G set plus 136 bulk MgO cells from Togo's PBE set, with response priors on
bulk ε∞ and the Au-atom polarisability. Each epoch took about 20 min per seed on one RTX 5060 Ti (16 GB). Every step,
with exact commands, is in [REPRODUCE.md](docs/electrostatics/REPRODUCE.md).

### Use

```python
from ase.build import bulk
from transformers_ace import TransformersACECalculator

calc = TransformersACECalculator(model_path="AuMgO_twosite_bf055_e1kw_bondlaw_r5_s43.pt", device="cpu")
atoms = bulk("MgO", "rocksalt", a=4.2557, cubic=True).repeat(2)
atoms.info["charge"] = 0.0           # net charge (e)
atoms.calc = calc
print(atoms.get_potential_energy(), atoms.get_forces().shape)
```

- **Checkpoints:** download them from the
  [v0.1 release](https://github.com/paramvir3/TRACE/releases/tag/trace-electrostatics-v0.1); their list and sha256
  are in [MODELS.md](docs/electrostatics/MODELS.md).
- **Inputs the calculator also takes:** charge states, spins and external fields
  ([user guide, §7.1](docs/electrostatics.md)).
- **Reproducing the benchmarks:** [REPRODUCE.md](docs/electrostatics/REPRODUCE.md).
- **Full guide:** [TRACE_ELECTROSTATICS.md](TRACE_ELECTROSTATICS.md).
<!-- END TRACE-Electrostatics release block -->

## Compatibility

These imports are equivalent:

```python
from transformers_ace import TransformersACE, TransformersACECalculator
from flashace import FlashACE, FlashACECalculator
```

## Acknowledgements

Transformers-ACE was developed with assistance from OpenAI Codex.

## License

See [LICENSE](LICENSE).

## Citation

[![arXiv](https://img.shields.io/badge/arXiv-2607.25652-b31b1b.svg)](https://arxiv.org/abs/2607.25652)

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
