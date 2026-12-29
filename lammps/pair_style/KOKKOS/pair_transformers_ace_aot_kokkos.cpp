/* ----------------------------------------------------------------------
   pair_style transformers_ace/aot/kk (2026-11-20): see pair_transformers_ace_aot_kokkos.h.
------------------------------------------------------------------------- */

#include "pair_transformers_ace_aot_kokkos.h"

#ifdef TRACE_AOT_CUDA

#include "atom_kokkos.h"
#include "atom_masks.h"
#include "comm.h"
#include "error.h"
#include "force.h"
#include "kokkos.h"
#include "neigh_list_kokkos.h"
#include "neigh_request.h"
#include "neighbor.h"
#include "update.h"
#include "domain.h"

#include <torch/cuda.h>
#include <typeinfo>
#include <c10/cuda/CUDAStream.h>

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
  // newton off: own reverse communication of the ghost forces, 3 float32 per ghost packed into 1.5 doubles; the
  // buffer is sized for 2 doubles per atom.
  comm_reverse = 2;
}

template <class DeviceType>
void PairTransformersACEAOTKokkos<DeviceType>::init_style()
{
  check_run("transformers_ace/aot/kk");
  // newton on: LAMMPS returns the ghost forces (3 doubles each). newton off (2026-11-25): this style returns them as
  // float32 in compute(); both settings (pair and bond) must be off, so that Verlet does no reverse communication.
  if (force->newton_pair == 0 && force->newton_bond != 0)
    error->all(FLERR, "pair_style transformers_ace/aot/kk with newton pair off needs newton bond off too (`newton off`)");
  if (!std::is_same_v<DeviceType, LMPDeviceType>)
    error->all(FLERR, "pair_style transformers_ace/aot/kk runs on the Kokkos device only");
  auto request = neighbor->add_request(this, NeighConst::REQ_FULL);
  request->set_kokkos_host(false);
  request->set_kokkos_device(true);
}

template <class DeviceType>
void PairTransformersACEAOTKokkos<DeviceType>::coeff(int narg, char **arg)
{
  PairTransformersACEAOT::coeff(narg, arg);
  z_map_ready_ = false;   // lammps_type_to_z_ may have changed; compute() rebuilds d_type_to_z_ from it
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
  if (nlocal <= 0) {
    // 2026-11-27: a rank without local atoms has no edges (receivers are local), so no model call; with newton off it
    // must still take part in the reverse communication, with zero ghost forces, or its neighbours wait for it.
    if (!force->newton_pair) {
      Kokkos::parallel_for(
          "trace:zero_ghost_forces", Kokkos::RangePolicy<DeviceType>(0, nall), KOKKOS_LAMBDA(const int i) {
            d_f(i, 0) = 0.0;
            d_f(i, 1) = 0.0;
            d_f(i, 2) = 0.0;
          });
      Kokkos::fence();
      d_f_ = d_f;
      reverse_ghost_forces(nlocal, nall);
      atomKK->modified(execution_space, datamask_modify);
    }
    return;
  }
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
  }
  {
    // Every step, not only on a rebuild (2026-11-27): types may change without one (fix atom/swap swaps types and
    // calls compute() with neighbor->ago != 0). One device pass over max_atoms rows.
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
  float *phi = device_delta_.data_ptr<float>();
  const float pad = static_cast<float>(2.0 * cutoff_);
  float inv_h[9];
  inverse_cell_f32(inv_h);
  const float i00 = inv_h[0], i01 = inv_h[1], i02 = inv_h[2], i10 = inv_h[3], i11 = inv_h[4], i12 = inv_h[5],
              i20 = inv_h[6], i21 = inv_h[7], i22 = inv_h[8];
  Kokkos::parallel_for(
      "trace:positions", Kokkos::RangePolicy<DeviceType>(0, max_atoms), KOKKOS_LAMBDA(const int i) {
        double r[3];
        for (int d = 0; d < 3; d++) {
          const float p = i < nall ? static_cast<float>(d_x(i, d)) : ((i == max_atoms - 1 && d == 0) ? pad : 0.0f);
          pos[3 * i + d] = p;
          r[d] = i < nall ? d_x(i, d) - static_cast<double>(p) : 0.0;   // float32 rounding residual (2026-11-24)
        }
        // phi = residual @ inverse(cell32); see the CPU style's header
        phi[3 * i + 0] = static_cast<float>(r[0] * i00 + r[1] * i10 + r[2] * i20);
        phi[3 * i + 1] = static_cast<float>(r[0] * i01 + r[1] * i11 + r[2] * i21);
        phi[3 * i + 2] = static_cast<float>(r[0] * i02 + r[1] * i12 + r[2] * i22);
      });
  Kokkos::fence();

  // Cutoff filter and order-preserving compaction (the CPU style's tier 4.13 device path, on Kokkos's candidates).
  int64_t nedges = 0;
  if (ncand_ > 0 && !torch_filter_) {
    // 2026-11-24: the cutoff test and the order-preserving compaction as one Kokkos scan over the candidates, writing
    // the kept (sender, receiver) pairs straight into the model's edge buffer. It replaces 12 ATen kernels and the host
    // sync of torch::nonzero (measured on water: ~0.65 ms per step, tier5_symmetric_cg/README.md, section G). Same
    // float32 test on the same coordinates; the compiler may contract the squares into FMAs, which can move only pairs
    // within one rounding of the margin, i.e. beyond r_c, where edges contribute exactly zero.
    const double margin = cutoff_ + (float32_edges_legacy_ ? 1.0e-4 : filter_margin());
    const float m2 = static_cast<float>(margin * margin);
    const int64_t nc = ncand_, me = max_edges_;
    auto cand = d_cand_;
    int64_t *ed = device_edges_.data_ptr<int64_t>();
    const float *p = device_pos_.data_ptr<float>();
    int64_t total = 0;
    Kokkos::parallel_scan(
        "trace:filter", Kokkos::RangePolicy<DeviceType, Kokkos::IndexType<int64_t>>(0, nc),
        KOKKOS_LAMBDA(const int64_t c, int64_t &update, const bool final) {
          const int64_t s = cand(c), r = cand(nc + c);
          const float d0 = p[3 * s + 0] - p[3 * r + 0], d1 = p[3 * s + 1] - p[3 * r + 1], d2 = p[3 * s + 2] - p[3 * r + 2];
          const bool keep = (d0 * d0 + d1 * d1) + d2 * d2 < m2;
          if (final && keep && update < me) {
            ed[update] = s;
            ed[me + update] = r;
          }
          update += keep ? 1 : 0;
        },
        total);
    nedges = total;
    if (nedges > max_edges_)
      error->one(FLERR, "TRACE/AOT: edge count " + std::to_string(nedges) + " exceeds the compiled capacity of " +
                            std::to_string(max_edges_) + ". Re-export with a larger --max-edges.");
  } else if (ncand_ > 0) {
    // TRACE_AOT_TORCH_FILTER=1: the previous ATen path (kept for comparison).
    auto options = torch::TensorOptions().dtype(torch::kInt64).device(device_);
    auto cand_t = torch::from_blob(d_cand_.data(), {2, ncand_}, options);
    auto xd = device_pos_.narrow(0, 0, nall);
    auto d = xd.index_select(0, cand_t[0]) - xd.index_select(0, cand_t[1]);
    auto d0 = d.select(1, 0), d1 = d.select(1, 1), d2 = d.select(1, 2);
    const double margin = cutoff_ + (float32_edges_legacy_ ? 1.0e-4 : filter_margin());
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
  // 2026-11-24: float32 rounding correction of every edge vector in the shift input, shift_e = phi[s] - phi[r], as one
  // Kokkos kernel. The edges were written on torch's stream; wait for it first, and fence before the model reads.
  if (!float32_edges_legacy_) {
    c10::cuda::getCurrentCUDAStream(device_.index()).synchronize();
    const int64_t n = nedges, stale = cached_shift_n_;
    const int64_t *es = device_edges_.data_ptr<int64_t>();
    const int64_t me = max_edges_;
    float *sh = device_shift_.data_ptr<float>();
    const float *ph = device_delta_.data_ptr<float>();
    Kokkos::parallel_for(
        "trace:edge_shift", Kokkos::RangePolicy<DeviceType>(0, n > stale ? n : stale), KOKKOS_LAMBDA(const int64_t e) {
          if (e < n) {
            const int64_t s = es[e], r = es[me + e];
            sh[3 * e + 0] = ph[3 * s + 0] - ph[3 * r + 0];
            sh[3 * e + 1] = ph[3 * s + 1] - ph[3 * r + 1];
            sh[3 * e + 2] = ph[3 * s + 2] - ph[3 * r + 2];
          } else {
            sh[3 * e + 0] = sh[3 * e + 1] = sh[3 * e + 2] = 0.0f;   // stale tail beyond this step's edges
          }
        });
    Kokkos::fence();
    cached_shift_n_ = n;
  }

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
  if (force->newton_pair) {
    Kokkos::parallel_for(
        "trace:forces", Kokkos::RangePolicy<DeviceType>(0, nall), KOKKOS_LAMBDA(const int i) {
          d_f(i, 0) += fo[3 * i + 0];
          d_f(i, 1) += fo[3 * i + 1];
          d_f(i, 2) += fo[3 * i + 2];
        });
  } else {
    // newton off (2026-11-25): LAMMPS clears only the local forces, so ghost rows are assigned, not added; then the
    // ghost forces go back to their owners through this style's float32 reverse communication.
    Kokkos::parallel_for(
        "trace:forces", Kokkos::RangePolicy<DeviceType>(0, nall), KOKKOS_LAMBDA(const int i) {
          if (i < nlocal) {
            d_f(i, 0) += fo[3 * i + 0];
            d_f(i, 1) += fo[3 * i + 1];
            d_f(i, 2) += fo[3 * i + 2];
          } else {
            d_f(i, 0) = fo[3 * i + 0];
            d_f(i, 1) = fo[3 * i + 1];
            d_f(i, 2) = fo[3 * i + 2];
          }
        });
    Kokkos::fence();
    d_f_ = d_f;
    reverse_ghost_forces(nlocal, nall);
  }
  eng_vdwl = outputs[0].detach().to(torch::kCPU).item<double>();
  if (debug_energy_)
    fprintf(stderr, "TRACE-E rank %d step %ld ago %d nall %d energy %.10f\n", comm->me, (long) update->ntimestep,
            neighbor->ago, nall, eng_vdwl);
  if (vflag) {
    const auto virial_t = outputs[2].detach().to(torch::kCPU);
    auto v = virial_t.accessor<float, 1>();
    for (int k = 0; k < 6; k++) virial[k] += v[k];
  }
  Kokkos::fence();
  atomKK->modified(execution_space, datamask_modify);
}

template <class DeviceType>
void PairTransformersACEAOTKokkos<DeviceType>::reverse_ghost_forces(int nlocal, int nall)
{
  // newton off: return the ghost rows of d_f_ to their owners (float32 reverse communication). Every rank must call
  // this every step, also one without local atoms: the exchange is point-to-point with the neighbouring ranks.
  // host path (legacy pair comm): the forces must be on the host before, and are newer there after
  reverse_on_host_ = lmp->kokkos->reverse_pair_comm_legacy;
  if (reverse_on_host_) {
    atomKK->modified(execution_space, F_MASK);
    atomKK->sync(Host, F_MASK);
  }
  if (debug_reverse_)
    fprintf(stderr, "TRACE-DBG rank %d reverse_comm start nlocal %d nall %d exec_space %d (Host %d HostKK %d) "
            "reverse_comm_device %d legacy %d gpu_aware %d comm class %s nprocs %d\n", comm->me, nlocal, nall,
            (int) execution_space, (int) Host, (int) HostKK, reverse_comm_device,
            lmp->kokkos->reverse_pair_comm_legacy, lmp->kokkos->gpu_aware_flag, typeid(*comm).name(), comm->nprocs);
  comm->reverse_comm(this);
  if (reverse_on_host_) {
    // back to the device at once: VerletKokkos marks the pair's datamask_modify as modified on the device after
    // compute(), which with a pending host modification aborts ("Concurrent modification of host and device views
    // in DualView atom:f", measured 2026-11-25)
    atomKK->modified(Host, F_MASK);
    atomKK->sync(execution_space, F_MASK);
  }
}

template <class DeviceType>
int PairTransformersACEAOTKokkos<DeviceType>::pack_reverse_comm_kokkos(int n, int first, DAT::tdual_double_1d &buf)
{
  // Ghost forces as float32, three per atom, packed contiguously into the double buffer; returns the doubles used, so
  // MPI sends 12 bytes per ghost. First-hop values are float32 numbers already (the package's output); a corner ghost
  // that received contributions in a later swap carries their double sum, rounded once here to float32 (<= 0.5 ulp).
  auto d_buf = buf.template view<DeviceType>();
  float *fb = reinterpret_cast<float *>(d_buf.data());
  auto f = d_f_;
  Kokkos::parallel_for(
      "trace:pack_reverse_f32", Kokkos::RangePolicy<DeviceType>(0, n), KOKKOS_LAMBDA(const int i) {
        fb[3 * i + 0] = static_cast<float>(f(first + i, 0));
        fb[3 * i + 1] = static_cast<float>(f(first + i, 1));
        fb[3 * i + 2] = static_cast<float>(f(first + i, 2));
      });
  if (debug_reverse_) {   // TRACE_AOT_DEBUG_REVERSE=1 (2026-11-25, diagnosis): what each swap carries
    double sum = 0.0;
    Kokkos::parallel_reduce("trace:dbg_pack", Kokkos::RangePolicy<DeviceType>(0, 3 * n),
                            KOKKOS_LAMBDA(const int k, double &acc) { acc += fabs(fb[k]); }, sum);
    fprintf(stderr, "TRACE-DBG rank %d pack   n %d first %d return %d sum|f| %.6e nlocal %d nghost %d\n", comm->me, n,
            first, (3 * n + 1) / 2, sum, atom->nlocal, atom->nghost);
  }
  return (3 * n + 1) / 2;
}

template <class DeviceType>
void PairTransformersACEAOTKokkos<DeviceType>::unpack_reverse_comm_kokkos(int n, DAT::tdual_int_1d list,
                                                                          DAT::tdual_double_1d &buf)
{
  auto d_buf = buf.template view<DeviceType>();
  const float *fb = reinterpret_cast<const float *>(d_buf.data());
  auto d_list = list.template view<DeviceType>();
  auto f = d_f_;
  Kokkos::parallel_for(
      "trace:unpack_reverse_f32", Kokkos::RangePolicy<DeviceType>(0, n), KOKKOS_LAMBDA(const int i) {
        const int j = d_list(i);
        f(j, 0) += fb[3 * i + 0];
        f(j, 1) += fb[3 * i + 1];
        f(j, 2) += fb[3 * i + 2];
      });
  if (debug_reverse_) {
    double sum = 0.0;
    int jmin = 0, jmax = 0;
    Kokkos::parallel_reduce("trace:dbg_unpack", Kokkos::RangePolicy<DeviceType>(0, 3 * n),
                            KOKKOS_LAMBDA(const int k, double &acc) { acc += fabs(fb[k]); }, sum);
    Kokkos::parallel_reduce("trace:dbg_min", Kokkos::RangePolicy<DeviceType>(0, n),
                            KOKKOS_LAMBDA(const int i, int &m) { m = d_list(i) < m ? d_list(i) : m; }, Kokkos::Min<int>(jmin));
    Kokkos::parallel_reduce("trace:dbg_max", Kokkos::RangePolicy<DeviceType>(0, n),
                            KOKKOS_LAMBDA(const int i, int &m) { m = d_list(i) > m ? d_list(i) : m; }, Kokkos::Max<int>(jmax));
    fprintf(stderr, "TRACE-DBG rank %d unpack n %d sum|f| %.6e list [%d, %d]\n", comm->me, n, sum, jmin, jmax);
  }
}

template <class DeviceType>
int PairTransformersACEAOTKokkos<DeviceType>::pack_reverse_comm(int n, int first, double *buf)
{
  // host path: the same float32 packing as pack_reverse_comm_kokkos, from the host copy of the forces
  float *fb = reinterpret_cast<float *>(buf);
  double **f = atom->f;
  for (int i = 0; i < n; i++)
    for (int k = 0; k < 3; k++) fb[3 * i + k] = static_cast<float>(f[first + i][k]);
  if (debug_reverse_)
    fprintf(stderr, "TRACE-DBG rank %d host pack   n %d first %d return %d\n", comm->me, n, first, (3 * n + 1) / 2);
  return (3 * n + 1) / 2;
}

template <class DeviceType>
void PairTransformersACEAOTKokkos<DeviceType>::unpack_reverse_comm(int n, int *list, double *buf)
{
  const float *fb = reinterpret_cast<const float *>(buf);
  double **f = atom->f;
  for (int i = 0; i < n; i++)
    for (int k = 0; k < 3; k++) f[list[i]][k] += fb[3 * i + k];
  if (debug_reverse_) fprintf(stderr, "TRACE-DBG rank %d host unpack n %d\n", comm->me, n);
}

namespace LAMMPS_NS {
template class PairTransformersACEAOTKokkos<LMPDeviceType>;
}

#endif    // TRACE_AOT_CUDA
