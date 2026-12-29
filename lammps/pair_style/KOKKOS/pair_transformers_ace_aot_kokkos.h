/* ----------------------------------------------------------------------
   pair_style transformers_ace/aot/kk — the TRACE AOTInductor pair style with LAMMPS data on the GPU (Kokkos).

   The CPU style (pair_transformers_ace_aot) copies positions to the GPU and forces back every step, and LAMMPS keeps
   its neighbour lists, ghost communication and integration on the host. With -k on -sf kk all of that stays on the
   device: the Kokkos full neighbour list is turned into candidate pairs on the GPU once per rebuild, positions are
   converted to float32 on the GPU (with their float32 rounding residual, which the package receives as the per-edge
   shift since 2026-11-24, so edge vectors carry only the rounding of |r_ij|), the same float32 cutoff filter and
   compaction run on the GPU, and the model's forces
   are added into atomKK->k_f on the GPU. Ghost forces go back to their owners either through LAMMPS's Kokkos reverse
   communication (newton on) or through this style's own float32 reverse communication (newton off, 2026-11-25; every
   rank takes part, also one without local atoms). Only the energy and the six virial components come back to the
   host. The model package, its metadata checks
   and the persistent model input buffers are the CPU style's (this class derives from it).
------------------------------------------------------------------------- */

#ifdef PAIR_CLASS
// clang-format off
PairStyle(transformers_ace/aot/kk,PairTransformersACEAOTKokkos<LMPDeviceType>);
PairStyle(transformers_ace/aot/kk/device,PairTransformersACEAOTKokkos<LMPDeviceType>);
// clang-format on
#else

#ifndef LMP_PAIR_TRANSFORMERS_ACE_AOT_KOKKOS_H
#define LMP_PAIR_TRANSFORMERS_ACE_AOT_KOKKOS_H

#include "error.h"
#include "kokkos_base.h"
#include "kokkos_type.h"
#include "pair_transformers_ace_aot.h"

namespace LAMMPS_NS {

#ifdef TRACE_AOT_CUDA
template <class DeviceType>
class PairTransformersACEAOTKokkos : public PairTransformersACEAOT, public KokkosBase {
 public:
  PairTransformersACEAOTKokkos(class LAMMPS *);
  void compute(int, int) override;
  void init_style() override;
  // 2026-11-27: a new pair_coeff (another element order or package) rebuilds the device type -> Z table.
  void coeff(int, char **) override;
  // 2026-11-25: with `newton off` the pair style returns its ghost forces itself, as float32 (12 bytes per ghost
  // instead of LAMMPS's 24), through CommKokkos's device path (see compute()).
  int pack_reverse_comm_kokkos(int, int, DAT::tdual_double_1d &) override;
  void unpack_reverse_comm_kokkos(int, DAT::tdual_int_1d, DAT::tdual_double_1d &) override;
  // Host versions: LAMMPS uses them whenever MPI is not GPU-aware and there is more than one rank (kokkos.cpp turns
  // "comm device" into "comm no" then; found 2026-11-25, when only these were missing and every ghost force was lost).
  int pack_reverse_comm(int, int, double *) override;
  void unpack_reverse_comm(int, int *, double *) override;

 private:
  void reverse_ghost_forces(int nlocal, int nall);   // newton off: every rank, every step (2026-11-27)
  typename ArrayTypes<DeviceType>::t_kkacc_1d_3 d_f_;   // the force view, for the float32 reverse communication
  bool debug_reverse_ = std::getenv("TRACE_AOT_DEBUG_REVERSE") != nullptr;
  bool reverse_on_host_ = false;
  Kokkos::View<int64_t *, DeviceType> d_cand_;       // capacity 2 * cand_capacity_; used as [2, ncand_]: senders at
                                                     // [0, ncand_), receivers at [ncand_, 2 ncand_)
  Kokkos::View<int64_t *, DeviceType> d_offsets_;    // per centre atom, prefix sums of numneigh
  Kokkos::View<int64_t *, DeviceType> d_type_to_z_;  // LAMMPS type -> atomic number
  int64_t cand_capacity_ = 0;
  bool z_map_ready_ = false;
  // 2026-11-24: cutoff filter as one Kokkos scan; TRACE_AOT_TORCH_FILTER=1 restores the ATen path.
  bool torch_filter_ = std::getenv("TRACE_AOT_TORCH_FILTER") != nullptr;
};
#else
// LAMMPS with Kokkos for CPUs must still build (2026-12-25).
template <class DeviceType>
class PairTransformersACEAOTKokkos : public PairTransformersACEAOT {
 public:
  PairTransformersACEAOTKokkos(class LAMMPS *lmp) : PairTransformersACEAOT(lmp)
  {
    error->all(FLERR, "pair_style transformers_ace/aot/kk needs a LibTorch that was built with CUDA (2.8 or newer)");
  }
};
#endif

}  // namespace LAMMPS_NS

#endif
#endif
