/* ----------------------------------------------------------------------
   pair_style transformers_ace/aot/kk (2026-11-20): see pair_transformers_ace_aot_kokkos.h.
------------------------------------------------------------------------- */

#include "pair_transformers_ace_aot_kokkos.h"

#include "atom_kokkos.h"
#include "atom_masks.h"
#include "comm.h"
#include "error.h"
#include "force.h"
#include "kokkos.h"
#include "neigh_list_kokkos.h"
#include "neigh_request.h"
#include "neighbor.h"

#include <torch/cuda.h>

#include <string>

using namespace LAMMPS_NS;

template <class DeviceType>
PairTransformersACEAOTKokkos<DeviceType>::PairTransformersACEAOTKokkos(LAMMPS *lmp) : PairTransformersACEAOT(lmp)
{
  kokkosable = 1;
  reverse_comm_device = 1;
  atomKK = (AtomKokkos *) atom;
  execution_space = ExecutionSpaceFromDevice<DeviceType>::space;
  datamask_read = X_MASK | F_MASK | TYPE_MASK;
  datamask_modify = F_MASK;
  // The CPU style's device-edge path is the one this class always uses.
  device_edges_mode_ = true;
}

template <class DeviceType>
void PairTransformersACEAOTKokkos<DeviceType>::init_style()
{
  if (force->newton_pair == 0) error->all(FLERR, "pair_style transformers_ace/aot/kk requires newton pair on");
  if (!std::is_same_v<DeviceType, LMPDeviceType>)
    error->all(FLERR, "pair_style transformers_ace/aot/kk runs on the Kokkos device only");
  auto request = neighbor->add_request(this, NeighConst::REQ_FULL);
  request->set_kokkos_host(false);
  request->set_kokkos_device(true);
}

template <class DeviceType>
void PairTransformersACEAOTKokkos<DeviceType>::compute(int eflag, int vflag)
{
  ev_init(eflag, vflag, 0);
  if (eflag_atom) error->all(FLERR, "pair_style transformers_ace/aot/kk does not provide per-atom energy");
  if (vflag_atom) error->all(FLERR, "pair_style transformers_ace/aot/kk does not provide per-atom virial");
  if (!device_.is_cuda()) error->all(FLERR, "pair_style transformers_ace/aot/kk needs a CUDA package and device");

  atomKK->sync(execution_space, datamask_read);
  auto d_x = atomKK->k_x.view<DeviceType>();
  auto d_f = atomKK->k_f.view<DeviceType>();
  auto d_type = atomKK->k_type.view<DeviceType>();
  auto *k_list = static_cast<NeighListKokkos<DeviceType> *>(list);
  auto d_ilist = k_list->d_ilist;
  auto d_numneigh = k_list->d_numneigh;
  auto d_neighbors = k_list->d_neighbors;
  const int inum = k_list->inum;
  const int nlocal = atom->nlocal;
  const int nall = atom->nlocal + atom->nghost;
  if (nlocal <= 0) return;
  if (max_local_ > 0 && nlocal > max_local_)
    error->one(FLERR, "TRACE/AOT: " + std::to_string(nlocal) + " local atoms exceeds the compiled local capacity of " +
                          std::to_string(max_local_) + ". Re-export with a larger --max-local.");
  if (nall + 2 > max_atoms_)
    error->one(FLERR, "TRACE/AOT: " + std::to_string(nall) + " atoms (local+ghost) exceeds the compiled capacity of " +
                          std::to_string(max_atoms_ - 2) + ". Re-export with a larger --max-atoms.");

  if (!z_map_ready_) {
    d_type_to_z_ = Kokkos::View<int64_t *, DeviceType>("trace:type_to_z", lammps_type_to_z_.size());
    auto h = Kokkos::create_mirror_view(d_type_to_z_);
    for (size_t t = 0; t < lammps_type_to_z_.size(); t++) h(t) = lammps_type_to_z_[t];
    Kokkos::deep_copy(d_type_to_z_, h);
    z_map_ready_ = true;
  }

  const int64_t max_atoms = max_atoms_;
  const bool topology_changed = neighbor->ago == 0 || cached_nall_ != nall || cached_nlocal_ != nlocal || ncand_ < 0;
  if (topology_changed) {
    if (sorted_receivers_) {
      int unsorted = 0;
      Kokkos::parallel_reduce(
          "trace:ilist_order", Kokkos::RangePolicy<DeviceType>(1, inum > 1 ? inum : 1),
          KOKKOS_LAMBDA(const int ii, int &bad) { bad += d_ilist(ii) <= d_ilist(ii - 1); }, unsorted);
      if (unsorted)
        error->one(FLERR, "TRACE/AOT: this package needs edges sorted by receiver, but the neighbour list's ilist is "
                          "not increasing. Re-export without --csr-edges.");
    }
    if ((int64_t) d_offsets_.extent(0) < inum + 1)
      d_offsets_ = Kokkos::View<int64_t *, DeviceType>("trace:offsets", inum + 1);
    auto offsets = d_offsets_;
    int64_t total = 0;
    Kokkos::parallel_scan(
        "trace:offsets", Kokkos::RangePolicy<DeviceType>(0, inum),
        KOKKOS_LAMBDA(const int ii, int64_t &update, const bool final) {
          if (final) offsets(ii) = update;
          update += d_numneigh(d_ilist(ii));
        },
        total);
    ncand_ = total;
    if (cand_capacity_ < ncand_) {
      cand_capacity_ = ncand_ + ncand_ / 8 + 1024;
      d_cand_ = Kokkos::View<int64_t *, DeviceType>("trace:cand", 2 * cand_capacity_);
    }
    auto cand = d_cand_;
    const int64_t nc = ncand_;
    Kokkos::parallel_for(
        "trace:candidates", Kokkos::RangePolicy<DeviceType>(0, inum), KOKKOS_LAMBDA(const int ii) {
          const int i = d_ilist(ii);
          const int64_t o = offsets(ii);
          const int n = d_numneigh(i);
          for (int jj = 0; jj < n; jj++) {
            cand(o + jj) = d_neighbors(i, jj) & NEIGHMASK;   // sender
            cand(nc + o + jj) = i;                           // receiver
          }
        });
    int64_t *z = device_z_.data_ptr<int64_t>();
    float *mask = device_mask_.data_ptr<float>();
    auto type_to_z = d_type_to_z_;
    Kokkos::parallel_for(
        "trace:species", Kokkos::RangePolicy<DeviceType>(0, max_atoms), KOKKOS_LAMBDA(const int i) {
          z[i] = i < nall ? type_to_z(d_type(i)) : int64_t(1);
          mask[i] = i < nlocal ? 1.0f : 0.0f;
        });
  }
  float *pos = device_pos_.data_ptr<float>();
  const float pad = static_cast<float>(2.0 * cutoff_);
  Kokkos::parallel_for(
      "trace:positions", Kokkos::RangePolicy<DeviceType>(0, max_atoms), KOKKOS_LAMBDA(const int i) {
        for (int d = 0; d < 3; d++)
          pos[3 * i + d] = i < nall ? static_cast<float>(d_x(i, d)) : ((i == max_atoms - 1 && d == 0) ? pad : 0.0f);
      });
  Kokkos::fence();

  // Cutoff filter and order-preserving compaction (the CPU style's tier 4.13 device path, on Kokkos's candidates).
  int64_t nedges = 0;
  if (ncand_ > 0) {
    auto options = torch::TensorOptions().dtype(torch::kInt64).device(device_);
    auto cand_t = torch::from_blob(d_cand_.data(), {2, ncand_}, options);
    auto xd = device_pos_.narrow(0, 0, nall);
    auto d = xd.index_select(0, cand_t[0]) - xd.index_select(0, cand_t[1]);
    auto d0 = d.select(1, 0), d1 = d.select(1, 1), d2 = d.select(1, 2);
    const double margin = cutoff_ + 1.0e-4;
    auto kept = torch::nonzero((d0 * d0 + d1 * d1) + d2 * d2 < static_cast<float>(margin * margin)).squeeze(1);
    nedges = kept.size(0);
    if (nedges > max_edges_)
      error->one(FLERR, "TRACE/AOT: edge count " + std::to_string(nedges) + " exceeds the compiled capacity of " +
                            std::to_string(max_edges_) + ". Re-export with a larger --max-edges.");
    if (nedges > 0) device_edges_.narrow(1, 0, nedges).copy_(cand_t.index_select(1, kept));
  }
  const int64_t tail_end = topology_changed ? max_edges_ : std::max<int64_t>(nedges, cached_nedges_);
  if (tail_end > nedges) {
    device_edges_[0].narrow(0, nedges, tail_end - nedges).fill_(max_atoms_ - 1);
    device_edges_[1].narrow(0, nedges, tail_end - nedges).fill_(max_atoms_ - 2);
  }
  cached_nedges_ = nedges;
  cached_nall_ = nall;
  cached_nlocal_ = nlocal;

  auto cell_t = cell_tensor().to(device_);
  std::vector<at::Tensor> inputs = {device_z_, device_pos_, cell_t, device_edges_, device_shift_, device_strain_,
                                    device_mask_};
  std::vector<at::Tensor> outputs;
  try {
    outputs = loader_->run(inputs);
  } catch (const std::exception &err) {
    error->one(FLERR, std::string("TRACE/AOT model execution failed: ") + err.what());
  }
  if (outputs.size() < 3) error->one(FLERR, "TRACE/AOT model returned fewer than three tensors");
  torch::cuda::synchronize();   // the model ran on torch's stream; Kokkos reads its forces next

  const auto forces = outputs[1].detach().contiguous();
  const float *fo = forces.data_ptr<float>();
  Kokkos::parallel_for(
      "trace:forces", Kokkos::RangePolicy<DeviceType>(0, nall), KOKKOS_LAMBDA(const int i) {
        d_f(i, 0) += fo[3 * i + 0];
        d_f(i, 1) += fo[3 * i + 1];
        d_f(i, 2) += fo[3 * i + 2];
      });
  eng_vdwl = outputs[0].detach().to(torch::kCPU).item<double>();
  if (vflag) {
    const auto virial_t = outputs[2].detach().to(torch::kCPU);
    auto v = virial_t.accessor<float, 1>();
    for (int k = 0; k < 6; k++) virial[k] += v[k];
  }
  Kokkos::fence();
  atomKK->modified(execution_space, datamask_modify);
}

namespace LAMMPS_NS {
template class PairTransformersACEAOTKokkos<LMPDeviceType>;
}
