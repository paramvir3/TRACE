/* ----------------------------------------------------------------------
   pair_style transformers_ace/aot/kk — the TRACE AOTInductor pair style with LAMMPS data on the GPU (Kokkos).

   The CPU style (pair_transformers_ace_aot) copies positions to the GPU and forces back every step, and LAMMPS keeps
   its neighbour lists, ghost communication and integration on the host. With -k on -sf kk all of that stays on the
   device: the Kokkos full neighbour list is turned into candidate pairs on the GPU once per rebuild, positions are
   converted to float32 on the GPU (with their float32 rounding residual, which the package receives as the per-edge
   shift since 2026-11-24, so edge vectors carry only the rounding of |r_ij|), the same float32 cutoff filter and
   compaction run on the GPU, and the model's forces
   are added into atomKK->k_f on the GPU (ghost forces are summed by LAMMPS's Kokkos reverse communication; newton pair
   on). Only the energy and the six virial components come back to the host. The model package, its metadata checks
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

#include "kokkos_base.h"
#include "kokkos_type.h"
#include "pair_transformers_ace_aot.h"

namespace LAMMPS_NS {

template <class DeviceType>
class PairTransformersACEAOTKokkos : public PairTransformersACEAOT, public KokkosBase {
 public:
  PairTransformersACEAOTKokkos(class LAMMPS *);
  void compute(int, int) override;
  void init_style() override;

 private:
  Kokkos::View<int64_t *, DeviceType> d_cand_;       // [2 * capacity]: senders, then receivers
  Kokkos::View<int64_t *, DeviceType> d_offsets_;    // per centre atom, prefix sums of numneigh
  Kokkos::View<int64_t *, DeviceType> d_type_to_z_;  // LAMMPS type -> atomic number
  int64_t cand_capacity_ = 0;
  bool z_map_ready_ = false;
};

}  // namespace LAMMPS_NS

#endif
#endif
