#ifdef PAIR_CLASS

PairStyle(transformers_ace/aot, PairTransformersACEAOT);

#else

#ifndef LMP_PAIR_TRANSFORMERS_ACE_AOT_H
#define LMP_PAIR_TRANSFORMERS_ACE_AOT_H

#include <cstdlib>
#include "pair_trace_base.h"

#include <torch/torch.h>
#include <torch/version.h>
// patch_lammps.sh copies this style into every LAMMPS, and LAMMPS compiles all of src, so it has to compile with any
// LibTorch (2026-12-25; until then LAMMPS could only be built with a LibTorch >= 2.8 that has CUDA):
//   TRACE_AOT_LOADER  LibTorch has the package loader with a device argument (2.8 or newer). Else the style only says so.
//   TRACE_AOT_CUDA    LibTorch was built with CUDA: only then does it bring cuda_cmake_macros.h, which its CUDA headers need.
#if TORCH_VERSION_MAJOR > 2 || (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 8)
#define TRACE_AOT_LOADER
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#if __has_include(<c10/cuda/impl/cuda_cmake_macros.h>)
#define TRACE_AOT_CUDA
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAStream.h>
#endif
#endif
#include <optional>

#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace LAMMPS_NS {

// Ahead-of-time compiled TRACE pair style.
//
// The .pt2 package produced by ``python -m transformers_ace.aot_deploy`` holds a
// fully compiled energy/force/virial program: the derivatives are baked into the
// graph by torch.func.grad, so this pair style performs no autograd of its own.
// The compiled program has *fixed* tensor extents, which is what allows the
// runtime to replay it as a small number of kernel launches instead of the
// ~2300 issued by the eager graph.
//
// Fixed extents are reconciled with LAMMPS' fluctuating atom and neighbour
// counts by padding. Padded atoms carry a zero local-energy mask, and padded
// edges join two padding atoms separated by 2*r_c, so the compact C2 envelope
// makes them contribute exactly zero to the density, the energy, the forces and
// the strain derivative. That inertness is verified to machine precision in
// tests/test_lammps_aot_padding.py.
#ifdef TRACE_AOT_LOADER
class PairTransformersACEAOT : public PairTraceBase {
 public:
  PairTransformersACEAOT(class LAMMPS *);
  ~PairTransformersACEAOT() override;

  void compute(int, int) override;
  void settings(int, char **) override;
  void coeff(int, char **) override;
  double init_one(int, int) override;
  void init_style() override;

 protected:
  void allocate();

  // protected (not private) since 2026-11-20 so the Kokkos variant (pair_transformers_ace_aot_kokkos) reuses the
  // loader, metadata and persistent device buffers.
  std::map<std::string, std::string> parse_metadata(const std::string &) const;
  std::vector<std::string> split_words(const std::string &) const;
  torch::Tensor cell_tensor() const;
  int local_rank() const;
  torch::Device resolve_device() const;
  void load_package(const std::string &path);

  std::unique_ptr<torch::inductor::AOTIModelPackageLoader> loader_;
  torch::Device device_ = torch::Device(torch::kCPU);
  std::string device_spec_ = "auto";
  bool model_loaded_ = false;
  double cutoff_ = 0.0;

  // Fixed extents baked into the compiled program.
  int64_t max_atoms_ = 0;
  int64_t max_edges_ = 0;
  // T6 (2026-11-19): the package runs node work on rows 0..max_local only; 0 means no such limit (older packages).
  int64_t max_local_ = 0;
  // Tier 4.8: the package's edge sums need edges sorted by receiver (metadata sorted_receivers=1).
  bool sorted_receivers_ = false;
  // Optional per-section timers (TRACE_AOT_PROFILE=1): tag map, edge filter, host fill, H2D, model run, D2H, fold.
  bool profile_ = std::getenv("TRACE_AOT_PROFILE") != nullptr;
  // TRACE_AOT_DEBUG_ENERGY=1 (2026-11-27, diagnosis): one stderr line per force call (step, ago, nall, energy).
  bool debug_energy_ = std::getenv("TRACE_AOT_DEBUG_ENERGY") != nullptr;
  double profile_ms_[7] = {0, 0, 0, 0, 0, 0, 0};
  long profile_calls_ = 0;
  long profile_skip_ = std::getenv("TRACE_AOT_PROFILE_SKIP") ? std::atol(std::getenv("TRACE_AOT_PROFILE_SKIP")) : 32;
  double profile_total_ms_ = 0.0, profile_between_ms_ = 0.0;
  std::chrono::steady_clock::time_point profile_last_end_{};

  std::vector<int64_t> lammps_type_to_z_;
  std::vector<std::string> model_type_symbols_;
  std::vector<int64_t> model_type_atomic_numbers_;

  // Reusable host staging buffers: the compiled program needs the same extents
  // every call, so these are allocated once and refilled in place.
  // Tier 2 (2026-11-19): pinned host staging and persistent device buffers; z and mask are re-sent only when
  // LAMMPS rebuilds its lists.
  torch::Tensor host_z_t_, host_pos_t_, host_mask_t_, host_edges_t_;
  torch::Tensor device_z_, device_pos_, device_mask_, device_edges_;
  std::vector<int> force_owner_;
  std::vector<int> cached_type_;   // the types z was built from (2026-11-27: types can change without a rebuild)
  std::vector<int64_t> edge_count_;
  int cached_nall_ = -1, cached_nlocal_ = -1;
  int64_t cached_nedges_ = 0;
  // Tier 2b (2026-11-19): edges filtered on the device. The candidate pairs of LAMMPS's neighbour list (cutoff + skin)
  // are uploaded once per rebuild; each step uploads only the coordinates, and the cutoff test and order-preserving
  // compaction run on the GPU (since Tier 4.13 in float32 on the model's own coordinates, with a 1e-4 A margin; it
  // was float64). TRACE_AOT_HOST_EDGES=1 restores the Tier 2 host filter.
  bool device_edges_mode_ = std::getenv("TRACE_AOT_HOST_EDGES") == nullptr;
  torch::Tensor host_x64_t_, device_x64_, device_cand_;   // x64: unused since Tier 4.13 (float32 filter), kept
  int64_t ncand_ = -1;
  // Tier 4.15: compaction without a host round trip. MEASURED LOSS (pc38, 2026-11-20, 3 interleaved runs, 2 threads:
  // CsPbI3 10k 4.50 -> 4.55, water 10.28 -> 10.59 ms per step: filling, scattering and copying the edge buffer cost
  // more than the CPU wait it removes). Opt-in with TRACE_AOT_SYNC_FREE_FILTER=1; nonzero() is the default.
  bool sync_free_filter_ = std::getenv("TRACE_AOT_SYNC_FREE_FILTER") != nullptr;
  torch::Tensor device_edges_scratch_, host_count_;
  bool pending_count_check_ = false;
  // Tier 4.7 (2026-11-19): the model call captured once as a CUDA graph and replayed every step (TRACE_AOT_CUDA_GRAPH=1;
  // opt-in until measured). Every model input lives in a persistent device buffer (the cell too), so one capture
  // stays valid for the whole run; the whole compute() runs on one dedicated stream.
  bool cuda_graph_mode_ = std::getenv("TRACE_AOT_CUDA_GRAPH") != nullptr;
#ifdef TRACE_AOT_CUDA
  std::unique_ptr<at::cuda::CUDAGraph> graph_;
  std::vector<at::Tensor> graph_outputs_;
  std::optional<c10::cuda::CUDAStream> graph_stream_;
#endif
  torch::Tensor device_cell_;
  long graph_warmups_ = 0;

  // Two of the seven model inputs are structurally constant for the whole run:
  //
  //   edge_shift  LAMMPS ghosts already carry unwrapped coordinates, so
  //               r_ij = r_j - r_i is the true minimum-image vector and the
  //               lattice shift S_ij is identically zero. (Since 2026-11-24 it
  //               carries the float32 rounding correction instead; see below.)
  //   strain      only the virial path perturbs it, and the derivative is
  //               already baked into the compiled program; it is evaluated at
  //               zero strain.
  //
  // At max_edges = 131072 the shift buffer alone is 1.57 MB, which was 41% of
  // the per-step host-to-device traffic and was re-zeroed and re-sent every
  // timestep to no effect. Both live on the device instead, written once.
  torch::Tensor device_shift_;
  torch::Tensor device_strain_;
  void allocate_static_inputs();

  // Edge vectors at the precision of the distance, not of the coordinates (2026-11-24). The package forms
  //   r_ij = pos[j] - pos[i] + shift_ij @ cell
  // in float32. With float32 absolute positions the difference carries the rounding of |x| (1e-6 A at 10-30 A,
  // 1.5e-5 A at 200 A), which in water moved forces by up to 1.2e-4 eV/A against the float64 model (and 4.4e-4 eV/A
  // for a cluster translated to 150 A) while the model itself was reproduced to <= 7e-6 eV/A given those coordinates
  // (experiments/inference_speed_2026-11-19/tier5_symmetric_cg/README.md, section C). So the shift input, which LAMMPS
  // never needed (ghosts carry image coordinates, see above), now carries the rounding residual:
  //   delta_i = x_i - float32(x_i)   (per atom, stored in float32: its own rounding is ~1e-13 A)
  //   shift_ij = (delta_j - delta_i) @ inverse(cell32)
  // so pos[j] - pos[i] (exact in float32: both lie on the coordinates' rounding grid) + shift @ cell32 equals
  // x_j - x_i up to one float32 rounding at the scale of |r_ij|. Forces (d/dpos) do not depend on the shift; the
  // virial uses the corrected vector. TRACE_AOT_FLOAT32_EDGES=1 restores the zero shift (legacy, for comparison).
  // Implementation (F4, measured: computing (delta_j - delta_i) @ inverse per edge with five torch passes cost 1.8-5.8%
  // per MD step on pc38): the per-atom phi_i = delta_i @ inverse(cell32) is formed where the float32 positions are
  // written, so per edge only shift_ij = phi_j - phi_i remains (exact by linearity: (phi_j - phi_i) @ cell32 =
  // delta_j - delta_i up to float32 rounding of a ~1e-6 A quantity).
  bool float32_edges_legacy_ = std::getenv("TRACE_AOT_FLOAT32_EDGES") != nullptr;
  torch::Tensor host_delta_t_, device_delta_;   // phi = delta @ inverse(cell32), [max_atoms, 3] float32; zero on padding
  int64_t cached_shift_n_ = 0;
  void inverse_cell_f32(float inv[9]) const;     // inverse of the float32 cell the package receives, in float64
  double filter_margin() const;                  // cutoff-test margin covering the float32 rounding of coordinates
  void write_edge_shift(int64_t n);              // device_shift_[0:n] = phi[sender] - phi[receiver]; tail zeroed
};
#else
class PairTransformersACEAOT : public PairTraceBase {     // its constructor stops with the reason
 public:
  PairTransformersACEAOT(class LAMMPS *);
  void compute(int, int) override {}
  void settings(int, char **) override {}
  void coeff(int, char **) override {}
};
#endif

}    // namespace LAMMPS_NS

#endif
#endif
