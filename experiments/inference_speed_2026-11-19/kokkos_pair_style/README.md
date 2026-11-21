# Kokkos pair style `transformers_ace/aot/kk` (2026-11-20/21)

Source: `lammps/pair_style/KOKKOS/pair_transformers_ace_aot_kokkos.{h,cpp}` (derives from the CPU style
`transformers_ace/aot`). Neighbour list, candidate pairs, float32 positions, the float32 cutoff filter and the force
accumulation stay on the GPU; only the energy and the six virial components come back to the host.

## Build (pc10, `~/pa483/lammps-trace/build-kk-aot`)

Kokkos CUDA (Kokkos_ARCH_BLACKWELL120) + OpenMP, MPI (Open MPI 4.1.6), libtorch from `~/venvs/torchnep` (torch 2.11,
CUDA 12.8 runtime), compiled through `nvcc_wrapper` (CUDA 13.4). Two fixes were needed:

- the style header uses LAMMPS's own form `PairStyle(name, Class<LMPDeviceType>)` (a `#define` alias is not expanded
  in the generated `style_pair.cpp`);
- `-DMKL_INCLUDE_DIR=/usr/include` (as in `build-aot`); without it Torch's CMake config fails the generate step.

The linker warns that `libcudart.so.12` (torch) and `libcudart.so.13` (Kokkos) are both linked; the runs below show
no effect of it.

Run with `-k on g 1 -sf kk -pk kokkos newton on neigh half` (the Symmetrix flags; the style requests a full list
itself). `neigh full` with `newton on` is refused by the KOKKOS package.

## Correctness (pc10)

Step-0 forces, Kokkos style against the CPU style, same package (`d415_*`), every atom (`logs/run.sh`, `logs/run.log`):

| system | atoms | max abs F (eV/Å) | max abs dF (eV/Å) | rms dF (eV/Å) |
|---|---:|---:|---:|---:|
| CsPbI3 10k | 10240 | 1.679 | 4.2e-7 | 7.4e-8 |
| water | 11664 | 16.08 | 1.15e-5 | 1.6e-6 |

Relative to the largest force: 2.5e-7 and 7e-7, float32 round-off (eps = 1.19e-7). Energies differ by one float32
ulp of the total (0.03 eV at 3.3e5 eV; 0.001 eV at 8.7e3 eV). The 130-step NVE runs (`logs/kk1.log`) agree to the last
printed digit for the first 30 steps (pressure to the 4th decimal) and conserve the total energy to the same digit afterwards.

## Speed (pc10, interleaved, OMP_NUM_THREADS=2; `logs/h2h.sh`, `logs/h2h.log`)

pc10 shares its CPU with another user's ORCA job (load 7.9-8.5). Another user's GPU job (rz391, PID 370257) started
during repeat 2; every run from the cs20k trace_kk of repeat 2 on is excluded (repeat 3 is 1.5-2.5x slower across all
codes). Clean runs: repeat 1 for all systems, repeat 2 for CsPbI3 10k.

ms per MD step (Loop time / 100 steps):

| system | TRACE CPU style | TRACE Kokkos | Symmetrix float32 | Symmetrix mixed | Kokkos vs CPU | vs Sym float32 | vs Sym mixed |
|---|---:|---:|---:|---:|---:|---:|---:|
| CsPbI3 10k (mean of 2) | 4.92 | 4.30 | 12.19 | 10.68 | 1.14x | 2.83x | 2.48x |
| CsPbI3 20k (rep 1) | 9.41 | 8.22 | 23.68 | 21.29 | 1.14x | 2.88x | 2.59x |
| water (rep 1) | 10.57 | 10.37 | 33.70 | 28.70 | 1.02x | 3.25x | 2.77x |

CsPbI3 at 2 fs: Kokkos 40.2 ns/day (10k), 21.0 ns/day (20k). Water is frozen positions (force evaluation only).

The earlier, separate repeat set (`logs/run.log`, no other GPU job): CsPbI3 10k 4.74 (CPU) vs 4.29 ms (Kokkos), water
10.50 vs 10.35 ms (medians of 3).

## Not yet done

- The reference benchmark on pc38 (idle machine; the pre-registered comparison with Symmetrix's 12.14 / 23.64 / 33.77
  ms): pc38 was busy with GRACE jobs on 2026-11-21.
- Two GPUs (pc10 + pc38, one MPI rank each): correctness against one GPU, then timing. Waits for pc38.
