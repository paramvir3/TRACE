# GPU performance, the AOT and Kokkos pair styles, multi-GPU

Moved verbatim from the README on 2026-11-28 (the README now keeps a summary).

## GPU performance and scaling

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
[`experiments/inference_speed_2026-11-19/h100_2026-11-28`](../experiments/inference_speed_2026-11-19/h100_2026-11-28)
([`REPRODUCE.md`](../experiments/inference_speed_2026-11-19/h100_2026-11-28/REPRODUCE.md)). The earlier H100 measurement
is kept in [`tests/run_lammps/benchmark_aot/results_h100`](../tests/run_lammps/benchmark_aot/results_h100).

## Kokkos pair style: speed, energy conservation, multi-GPU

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
criteria: [`experiments/inference_speed_2026-11-19/BENCHMARKS.md`](../experiments/inference_speed_2026-11-19/BENCHMARKS.md)
and, for water, [`benchmark_water/README.md`](../experiments/inference_speed_2026-11-19/benchmark_water/README.md).

## Building the AOT pair style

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

