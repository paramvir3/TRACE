#include "pair_transformers_ace_aot.h"

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "neigh_list.h"
#include "neigh_request.h"
#include "neighbor.h"
#include "update.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <chrono>
#include <torch/cuda.h>
#ifdef TRACE_AOT_CUDA
#include <c10/cuda/CUDAGuard.h>
#endif

using namespace LAMMPS_NS;

#ifndef TRACE_AOT_LOADER
PairTransformersACEAOT::PairTransformersACEAOT(LAMMPS *lmp) : PairTraceBase(lmp)
{
  error->all(FLERR, "pair_style transformers_ace/aot needs LibTorch 2.8 or newer; this LAMMPS was built with LibTorch " TORCH_VERSION
                    ". Use pair_style transformers_ace, or rebuild.");
}
#else

PairTransformersACEAOT::PairTransformersACEAOT(LAMMPS *lmp) : PairTraceBase(lmp) {}

PairTransformersACEAOT::~PairTransformersACEAOT()
{
  if (copymode) return;
  if (profile_ && profile_calls_ > profile_skip_ && comm->me == 0) {
    static const char *names[7] = {"tag map", "edge filter", "host fill", "H2D", "model run", "D2H", "fold"};
    const long n = profile_calls_ - profile_skip_;
    std::cout << "TRACE/AOT profile over " << n << " calls after " << profile_skip_ << " untimed (ms per call):";
    for (int k = 0; k < 7; k++) std::cout << "  " << names[k] << " " << profile_ms_[k] / n;
    std::cout << "  | compute total " << profile_total_ms_ / n << "  between calls " << profile_between_ms_ / std::max(n - 1, 1L)
              << "\n";
  }
  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
  }
}

void PairTransformersACEAOT::allocate()
{
  allocated = 1;
  const int n = atom->ntypes;
  memory->create(setflag, n + 1, n + 1, "pair:setflag");
  memory->create(cutsq, n + 1, n + 1, "pair:cutsq");
}

void PairTransformersACEAOT::settings(int narg, char **arg)
{
  device_spec_ = "auto";
  if (narg == 0) return;
  if (narg == 2 && strcmp(arg[0], "device") == 0) {
    device_spec_ = arg[1];
    return;
  }
  error->all(FLERR,
             "Illegal pair_style transformers_ace/aot command. Use: "
             "pair_style transformers_ace/aot [device auto|cpu|cuda|cuda:N]");
}

std::vector<std::string> PairTransformersACEAOT::split_words(const std::string &line) const
{
  std::stringstream stream(line);
  std::vector<std::string> words;
  std::string word;
  while (stream >> word) words.push_back(word);
  return words;
}

std::map<std::string, std::string>
PairTransformersACEAOT::parse_metadata(const std::string &text) const
{
  std::map<std::string, std::string> fields;
  std::stringstream stream(text);
  std::string line;
  while (std::getline(stream, line)) {
    const auto pos = line.find('=');
    if (pos == std::string::npos) continue;
    fields[line.substr(0, pos)] = line.substr(pos + 1);
  }
  return fields;
}

int PairTransformersACEAOT::local_rank() const
{
  for (const char *name : {"OMPI_COMM_WORLD_LOCAL_RANK", "MV2_COMM_WORLD_LOCAL_RANK",
                           "SLURM_LOCALID", "LOCAL_RANK"}) {
    const char *value = std::getenv(name);
    if (value != nullptr) return std::atoi(value);
  }
  return comm->me;
}

torch::Device PairTransformersACEAOT::resolve_device() const
{
  if (device_spec_ == "cpu") return torch::Device(torch::kCPU);
  if (device_spec_.rfind("cuda", 0) == 0) {
    if (!torch::cuda::is_available())
      error->all(FLERR, "pair_style transformers_ace/aot requested CUDA but LibTorch reports none");
    if (device_spec_ == "cuda") {
      const int ndev = static_cast<int>(torch::cuda::device_count());
      return torch::Device(torch::kCUDA, ndev > 0 ? local_rank() % ndev : 0);
    }
    return torch::Device(device_spec_);
  }
  if (device_spec_ != "auto")
    error->all(FLERR, "pair_style transformers_ace/aot device must be auto, cpu, cuda or cuda:N");
  if (torch::cuda::is_available()) {
    const int ndev = static_cast<int>(torch::cuda::device_count());
    return torch::Device(torch::kCUDA, ndev > 0 ? local_rank() % ndev : 0);
  }
  return torch::Device(torch::kCPU);
}

torch::Tensor PairTransformersACEAOT::cell_tensor() const
{
  // Row-vector cell, matching Eq. (4): r_ij = r_j - r_i + S_ij h.
  auto cell = torch::zeros({3, 3}, torch::TensorOptions().dtype(torch::kFloat32));
  auto acc = cell.accessor<float, 2>();
  acc[0][0] = static_cast<float>(domain->xprd);
  acc[1][0] = static_cast<float>(domain->xy);
  acc[1][1] = static_cast<float>(domain->yprd);
  acc[2][0] = static_cast<float>(domain->xz);
  acc[2][1] = static_cast<float>(domain->yz);
  acc[2][2] = static_cast<float>(domain->zprd);
  return cell;
}

void PairTransformersACEAOT::load_package(const std::string &path)
{
  try {
    const int index = device_.is_cuda() ? device_.index() : -1;
    loader_ = std::make_unique<torch::inductor::AOTIModelPackageLoader>(
        // Single-threaded runner (no locking, no events between runners) when the call is captured as a CUDA graph.
        path, "model", /*run_single_threaded=*/cuda_graph_mode_, /*num_runners=*/1, index);
  } catch (const std::exception &err) {
    std::string message = "Could not load TRACE AOTI package: " + path + " (" + err.what() + ")";
    error->all(FLERR, message.c_str());
  }
  model_loaded_ = true;
}

void PairTransformersACEAOT::coeff(int narg, char **arg)
{
  if (!allocated) allocate();

  const int ntypes = atom->ntypes;
  if (narg != 3 + ntypes)
    error->all(FLERR, "pair_coeff must be: * * model.pt2 type1 type2 ...");
  if (strcmp(arg[0], "*") != 0 || strcmp(arg[1], "*") != 0)
    error->all(FLERR, "pair_coeff transformers_ace/aot requires leading '* *'");

  for (int i = 1; i <= ntypes; i++)
    for (int j = i; j <= ntypes; j++) setflag[i][j] = 0;

  const std::string model_path(arg[2]);
  device_ = resolve_device();
  load_package(model_path);

  // aot_deploy writes the contract next to the package as <model>.metadata.txt.
  const std::string meta_path = model_path + ".metadata.txt";
  std::ifstream meta_stream(meta_path);
  if (!meta_stream)
    error->all(FLERR, ("Missing AOTI metadata file: " + meta_path).c_str());
  std::stringstream buffer;
  buffer << meta_stream.rdbuf();
  const auto metadata = parse_metadata(buffer.str());

  for (const char *key : {"r_max", "type_symbols", "type_atomic_numbers", "max_atoms", "max_edges"})
    if (!metadata.count(key))
      error->all(FLERR, ("TRACE AOTI metadata is missing field: " + std::string(key)).c_str());

  // The metadata is the contract between aot_deploy and this pair style: units,
  // padding scheme, and force/virial sign conventions all travel through it. A
  // future format revision that silently changed any of those would produce
  // plausible-looking but wrong dynamics, so refuse anything unrecognised.
  const std::string expected_format = "transformers_ace_aoti_v1";
  const auto format = metadata.find("format");
  if (format == metadata.end() || format->second != expected_format)
    error->all(FLERR, ("TRACE AOTI metadata format mismatch: expected " + expected_format +
                       ", got " + (format == metadata.end() ? "<missing>" : format->second) +
                       ". Re-export the model with this version of transformers_ace.aot_deploy.")
                          .c_str());

  cutoff_ = std::stod(metadata.at("r_max"));
  max_atoms_ = std::stoll(metadata.at("max_atoms"));
  max_edges_ = std::stoll(metadata.at("max_edges"));
  // Packages exported with --max-local compute node work on the first max_local rows only; local atoms
  // must fit there (checked every step below). Older packages carry no such field.
  max_local_ = metadata.count("max_local") ? std::stoll(metadata.at("max_local")) : 0;
  sorted_receivers_ = metadata.count("sorted_receivers") && metadata.at("sorted_receivers") == "1";
  model_type_symbols_ = split_words(metadata.at("type_symbols"));
  const auto z_words = split_words(metadata.at("type_atomic_numbers"));
  if (model_type_symbols_.size() != z_words.size())
    error->all(FLERR, "TRACE AOTI metadata type_symbols/type_atomic_numbers mismatch");
  model_type_atomic_numbers_.clear();
  for (const auto &word : z_words) model_type_atomic_numbers_.push_back(std::stoll(word));

  lammps_type_to_z_.assign(ntypes + 1, -1);
  for (int t = 1; t <= ntypes; t++) {
    const std::string symbol(arg[2 + t]);
    auto found = std::find(model_type_symbols_.begin(), model_type_symbols_.end(), symbol);
    if (found == model_type_symbols_.end())
      error->all(FLERR, ("Element " + symbol + " is not in the TRACE model type map").c_str());
    lammps_type_to_z_[t] =
        model_type_atomic_numbers_[std::distance(model_type_symbols_.begin(), found)];
  }

  // Fixed extents: allocate the staging buffers once.
  allocate_static_inputs();

  if (comm->me == 0) {
    std::cout << "TRACE/AOT: " << model_path << " on " << device_
              << "  r_c=" << cutoff_ << "  capacity: " << max_atoms_ << " atoms, "
              << max_edges_ << " edges\n";
  }

  for (int i = 1; i <= ntypes; i++)
    for (int j = i; j <= ntypes; j++) setflag[i][j] = 1;
}

double PairTransformersACEAOT::init_one(int, int)
{
  if (!model_loaded_) error->all(FLERR, "pair_style transformers_ace/aot has no model loaded");
  return cutoff_;
}

void PairTransformersACEAOT::init_style()
{
  check_run("transformers_ace/aot");
  if (force->newton_pair == 0) error->all(FLERR, "pair_style transformers_ace/aot requires newton pair on");
  neighbor->add_request(this, NeighConst::REQ_FULL);
}

void PairTransformersACEAOT::inverse_cell_f32(float inv[9]) const
{
  // The cell exactly as cell_tensor() hands it to the package (float32 values), inverted in float64. Row-vector
  // convention, lower triangular: rows a = (xprd, 0, 0), b = (xy, yprd, 0), c = (xz, yz, zprd).
  const double a0 = static_cast<float>(domain->xprd), b0 = static_cast<float>(domain->xy),
               b1 = static_cast<float>(domain->yprd), c0 = static_cast<float>(domain->xz),
               c1 = static_cast<float>(domain->yz), c2 = static_cast<float>(domain->zprd);
  const double m[9] = {1.0 / a0, 0.0, 0.0,
                       -b0 / (a0 * b1), 1.0 / b1, 0.0,
                       (b0 * c1 - b1 * c0) / (a0 * b1 * c2), -c1 / (b1 * c2), 1.0 / c2};
  for (int k = 0; k < 9; k++) inv[k] = static_cast<float>(m[k]);
}

double PairTransformersACEAOT::filter_margin() const
{
  // The float32 cutoff test sees each coordinate rounded by at most u |x| (u = 2^-24), so a distance by at most
  // 2 sqrt(3) u max|x|. 8 u max|x| (max|x| over the box plus the ghost shell) plus 1e-4 A keeps the kept set a superset
  // of the edges inside r_c in any box; edges beyond r_c contribute exactly zero. (The fixed 1e-4 A of Tier 4.13 was
  // below that rounding for coordinates beyond ~800 A.)
  // 2026-11-27: the bounding box of a triclinic cell (boxlo/hi_bound include the tilt, set only when triclinic).
  const double *lo = domain->triclinic ? domain->boxlo_bound : domain->boxlo;
  const double *hi = domain->triclinic ? domain->boxhi_bound : domain->boxhi;
  double extent = 0.0;
  for (int k = 0; k < 3; k++) extent = std::max({extent, std::fabs(lo[k]), std::fabs(hi[k])});
  extent += 2.0 * (cutoff_ + neighbor->skin);
  return 1.0e-4 + 8.0 * 5.9604644775390625e-08 * extent;
}

void PairTransformersACEAOT::write_edge_shift(int64_t n)
{
  if (n > 0) {
    auto s = device_edges_[0].narrow(0, 0, n), r = device_edges_[1].narrow(0, 0, n);
    auto out = device_shift_.narrow(0, 0, n);
    torch::sub_out(out, device_delta_.index_select(0, s), device_delta_.index_select(0, r));   // phi_j - phi_i
  }
  if (cached_shift_n_ > n) device_shift_.narrow(0, n, cached_shift_n_ - n).zero_();
  cached_shift_n_ = std::max<int64_t>(n, 0);
}

void PairTransformersACEAOT::allocate_static_inputs()
{
  const auto options = torch::TensorOptions().dtype(torch::kFloat32).device(device_);
  device_shift_ = torch::zeros({max_edges_, 3}, options);
  device_delta_ = torch::zeros({max_atoms_, 3}, options);
  cached_shift_n_ = 0;
  device_strain_ = torch::zeros({6}, options);
  // Host staging in page-locked memory (when a CUDA device is used) so the per-step copies are asynchronous DMA.
  const bool pin = device_.is_cuda();
  const auto host_i64 = torch::TensorOptions().dtype(torch::kInt64).pinned_memory(pin);
  const auto host_f32 = torch::TensorOptions().dtype(torch::kFloat32).pinned_memory(pin);
  host_z_t_ = torch::ones({max_atoms_}, host_i64);
  host_pos_t_ = torch::zeros({max_atoms_, 3}, host_f32);
  host_delta_t_ = torch::zeros({max_atoms_, 3}, host_f32);
  host_mask_t_ = torch::zeros({max_atoms_}, host_f32);
  host_edges_t_ = torch::zeros({2, max_edges_}, host_i64);
  device_z_ = torch::ones({max_atoms_}, torch::TensorOptions().dtype(torch::kInt64).device(device_));
  device_pos_ = torch::zeros({max_atoms_, 3}, options);
  device_mask_ = torch::zeros({max_atoms_}, options);
  device_edges_ = torch::zeros({2, max_edges_}, torch::TensorOptions().dtype(torch::kInt64).device(device_));
  cached_nall_ = cached_nlocal_ = -1;
  cached_type_.clear();   // a new pair_coeff may map the types to other species
  cached_nedges_ = 0;
  device_edges_mode_ = device_edges_mode_ && device_.is_cuda();
  ncand_ = -1;
  if (cuda_graph_mode_)
    // Tier 4.7, measured 2026-11-19 on pc10 (tools/speed/bench_cudagraph.py): replay no faster than plain calls
    // (CsPbI3 10k 4.37 vs 4.24 ms; water 15.02 vs 14.44 ms), and a replay after moving the atoms in place disagreed
    // with a fresh plain call (unexplained). Kept for the record; refused until that is resolved.
    error->all(FLERR, "TRACE/AOT: TRACE_AOT_CUDA_GRAPH is disabled (no measured gain; failed a moved-positions check)");
  cuda_graph_mode_ = cuda_graph_mode_ && device_.is_cuda();
#ifdef TRACE_AOT_CUDA
  if (cuda_graph_mode_) {
    graph_stream_ = c10::cuda::getStreamFromPool(/*isHighPriority=*/false, device_.index());
    device_cell_ = torch::zeros({3, 3}, options);
  }
#endif
  if (device_edges_mode_) {
    device_edges_scratch_ = torch::empty({2, max_edges_ + 1}, torch::TensorOptions().dtype(torch::kInt64).device(device_));
    host_count_ = torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt64).pinned_memory(pin));
  }
  pending_count_check_ = false;
#ifdef TRACE_AOT_CUDA
  graph_.reset();
  graph_outputs_.clear();
#endif
  graph_warmups_ = 0;
}

void PairTransformersACEAOT::compute(int eflag, int vflag)
{
  ev_init(eflag, vflag);
  // Optional section timers (TRACE_AOT_PROFILE=1), printed at destruction; no effect on results.
  using clk = std::chrono::steady_clock;
  auto mark = clk::now();
  // Steady state only: the first TRACE_AOT_PROFILE_SKIP calls (default 32: package load, warm-up) are not timed.
  const bool timing = profile_ && profile_calls_ >= profile_skip_;
  auto lap = [&](int k) {
    if (!timing) return;
    if (device_.is_cuda()) torch::cuda::synchronize();
    const auto now = clk::now();
    profile_ms_[k] += std::chrono::duration<double, std::milli>(now - mark).count();
    mark = now;
  };
  if (profile_) profile_calls_++;
  // Whole compute() (from here to return, synchronised at the end) and the host time between calls (LAMMPS's own work).
  struct TotalTimer {
    bool on;
    double *total, *between;
    std::chrono::steady_clock::time_point *last_end;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    ~TotalTimer() {
      if (!on) return;
      torch::cuda::synchronize();
      const auto end = std::chrono::steady_clock::now();
      *total += std::chrono::duration<double, std::milli>(end - start).count();
      if (last_end->time_since_epoch().count() != 0)
        *between += std::chrono::duration<double, std::milli>(start - *last_end).count();
      *last_end = end;
    }
  } total_timer{timing && device_.is_cuda(), &profile_total_ms_, &profile_between_ms_, &profile_last_end_};
#ifdef TRACE_AOT_CUDA
  std::optional<c10::cuda::CUDAStreamGuard> stream_guard;
  if (cuda_graph_mode_) stream_guard.emplace(*graph_stream_);
#endif

  // Checked before any work, not after: the model returns a single extensive
  // energy and a global virial, so neither per-atom decomposition exists. The
  // per-atom arrays that ev_init just zeroed would otherwise be reported as
  // genuine zeros by compute pe/atom and compute stress/atom.
  if (eflag_atom)
    error->all(FLERR, "pair_style transformers_ace/aot does not provide per-atom energy");
  if (vflag_atom)
    error->all(FLERR, "pair_style transformers_ace/aot does not provide per-atom virial");

  const int nlocal = atom->nlocal;
  const int nall = atom->nlocal + atom->nghost;
  if (nlocal <= 0) return;

  double **x = atom->x;
  double **f = atom->f;
  int *type = atom->type;
  tagint *tag = atom->tag;

  // Atom identities (owner map, species, mask) change only when LAMMPS rebuilds its lists; between rebuilds ghosts
  // are the same atoms with updated coordinates (Tier 2, 2026-11-19: rebuilt on reneighbour steps only).
  const bool topology_changed = neighbor->ago == 0 || cached_nall_ != nall || cached_nlocal_ != nlocal;
  // Serial runs fold ghost forces back onto their owning local atom by tag.
  if (comm->nprocs == 1 && topology_changed) {
    std::unordered_map<tagint, int> local_by_tag;
    local_by_tag.reserve(nlocal);
    for (int i = 0; i < nlocal; i++) local_by_tag[tag[i]] = i;
    force_owner_.assign(nall, -1);
    for (int i = 0; i < nlocal; i++) force_owner_[i] = i;
    for (int i = nlocal; i < nall; i++) {
      auto found = local_by_tag.find(tag[i]);
      if (found != local_by_tag.end()) force_owner_[i] = found->second;
    }
  }
  const std::vector<int> &force_owner = force_owner_;

  if (max_local_ > 0 && nlocal > max_local_) {
    std::string message = "TRACE/AOT: " + std::to_string(nlocal) +
                          " local atoms exceeds the compiled local capacity of " + std::to_string(max_local_) +
                          ". Re-export with a larger --max-local.";
    error->one(FLERR, message.c_str());
  }

  if (nall + 2 > max_atoms_) {
    std::string message = "TRACE/AOT: " + std::to_string(nall) +
                          " atoms (local+ghost) exceeds the compiled capacity of " +
                          std::to_string(max_atoms_ - 2) +
                          ". Re-export with a larger --max-atoms.";
    error->one(FLERR, message.c_str());
  }

  lap(0);
  if (sorted_receivers_ && topology_changed) {
    // Edges are emitted in ilist order with the centre atom as receiver, so they are sorted by receiver exactly when
    // ilist is increasing; the package's receiver-major edge sums (Tier 4.8) need that.
    for (int ii = 1; ii < list->inum; ii++)
      if (list->ilist[ii] <= list->ilist[ii - 1])
        error->one(FLERR, "TRACE/AOT: this package needs edges sorted by receiver, but the neighbour list's ilist "
                          "is not increasing. Re-export without --csr-edges.");
  }
  int64_t nedges = 0;
  if (device_edges_mode_) {
    // ---- Tier 2b: candidates once per rebuild, cutoff test and compaction on the device ----
    int *ilist = list->ilist;
    int *numneigh = list->numneigh;
    int **firstneigh = list->firstneigh;
    const int inum = list->inum;
    if (topology_changed || ncand_ < 0) {
      edge_count_.resize(inum + 1);
      edge_count_[0] = 0;
      for (int ii = 0; ii < inum; ii++) edge_count_[ii + 1] = edge_count_[ii] + numneigh[ilist[ii]];
      ncand_ = edge_count_[inum];
      auto host_cand = torch::empty({2, std::max<int64_t>(ncand_, 1)},
                                    torch::TensorOptions().dtype(torch::kInt64).pinned_memory(true));
      int64_t *cand = host_cand.data_ptr<int64_t>();
      const int64_t stride = host_cand.size(1);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
      for (int ii = 0; ii < inum; ii++) {
        const int i = ilist[ii];
        const int *jlist = firstneigh[i];
        int64_t e = edge_count_[ii];
        for (int jj = 0; jj < numneigh[i]; jj++, e++) {
          cand[e] = jlist[jj] & NEIGHMASK;   // sender
          cand[stride + e] = i;              // receiver
        }
      }
      device_cand_ = host_cand.narrow(1, 0, ncand_).to(device_, /*non_blocking=*/false);
    }
    // Tier 4.13 (2026-11-20): positions go up once, as the model's own float32 coordinates, and the cutoff test runs
    // on them with a margin. Edges beyond the cutoff contribute exactly zero (compact envelope, clamped splines), so
    // any superset of the model's in-cutoff edges gives the same energy, forces and virial; the 1e-4 A margin is ~20x
    // the float32 rounding of a 6 A distance, so no edge the model sees inside r_c can be dropped.
    float *pos = host_pos_t_.data_ptr<float>();
    float *dl = host_delta_t_.data_ptr<float>();
    float inv[9];
    inverse_cell_f32(inv);
    if (topology_changed) {
      std::fill(pos, pos + 3 * max_atoms_, 0.0f);
      std::fill(dl, dl + 3 * max_atoms_, 0.0f);
    }
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < nall; i++) {
      double d[3];
      for (int k = 0; k < 3; k++) {
        const float p = static_cast<float>(x[i][k]);
        pos[3 * i + k] = p;
        d[k] = x[i][k] - static_cast<double>(p);   // rounding residual (2026-11-24)
      }
      for (int k = 0; k < 3; k++)                   // phi = delta @ inverse(cell32)
        dl[3 * i + k] = static_cast<float>(d[0] * inv[k] + d[1] * inv[3 + k] + d[2] * inv[6 + k]);
    }
    pos[3 * (max_atoms_ - 1) + 0] = static_cast<float>(2.0 * cutoff_);
    lap(1);
    device_pos_.copy_(host_pos_t_, /*non_blocking=*/true);
    if (!float32_edges_legacy_) device_delta_.copy_(host_delta_t_, /*non_blocking=*/true);
    auto xd = device_pos_.narrow(0, 0, nall);
    auto d = xd.index_select(0, device_cand_[0]) - xd.index_select(0, device_cand_[1]);
    auto d0 = d.select(1, 0), d1 = d.select(1, 1), d2 = d.select(1, 2);
    const double margin = cutoff_ + (float32_edges_legacy_ ? 1.0e-4 : filter_margin());
    auto keep = (d0 * d0 + d1 * d1) + d2 * d2 < static_cast<float>(margin * margin);
    if (sync_free_filter_) {
      // Tier 4.15 (2026-11-20): order-preserving compaction without a host round trip. Kept edge e goes to slot
      // cumsum(keep)[e] - 1 of a scratch [2, max_edges + 1] pre-filled with the padding pattern; dropped edges and any
      // beyond the capacity go to the dump column max_edges. The count is copied to pinned host memory asynchronously
      // and checked after the force copy (which synchronises), before any force is applied.
      auto pos = torch::cumsum(keep.to(torch::kInt64), 0);
      auto dest = torch::where(keep & (pos <= max_edges_), pos - 1, torch::full_like(pos, max_edges_));
      device_edges_scratch_[0].fill_(max_atoms_ - 1);
      device_edges_scratch_[1].fill_(max_atoms_ - 2);
      if (ncand_ > 0) {
        device_edges_scratch_.index_copy_(1, dest, device_cand_);
        host_count_.copy_(pos.narrow(0, ncand_ - 1, 1), /*non_blocking=*/true);
      } else {
        host_count_.zero_();
      }
      device_edges_.copy_(device_edges_scratch_.narrow(1, 0, max_edges_));
      nedges = -1;                                       // known after the force copy (pending_count_check_)
      pending_count_check_ = true;
    } else {
      auto kept = torch::nonzero(keep).squeeze(1);
      nedges = kept.size(0);
      if (nedges > max_edges_) {
        std::string message = "TRACE/AOT: edge count " + std::to_string(nedges) + " exceeds the compiled capacity of " +
                              std::to_string(max_edges_) + ". Re-export with a larger --max-edges.";
        error->one(FLERR, message.c_str());
      }
      if (nedges > 0) device_edges_.narrow(1, 0, nedges).copy_(device_cand_.index_select(1, kept));
      const int64_t tail_end = topology_changed ? max_edges_ : std::max<int64_t>(nedges, cached_nedges_);
      if (tail_end > nedges) {
        device_edges_[0].narrow(0, nedges, tail_end - nedges).fill_(max_atoms_ - 1);
        device_edges_[1].narrow(0, nedges, tail_end - nedges).fill_(max_atoms_ - 2);
      }
    }
  }
  lap(1);
  if (!device_edges_mode_) {
  // ---- build the directed edge list (neighbour -> centre), as in Eq. (4) ----
  // Two parallel passes (count, then fill at prefix-sum offsets) give exactly the serial loop's edge order.
  int *ilist = list->ilist;
  int *numneigh = list->numneigh;
  int **firstneigh = list->firstneigh;
  const double cutsq_model = cutoff_ * cutoff_;
  const int inum = list->inum;
  edge_count_.resize(inum + 1);
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (int ii = 0; ii < inum; ii++) {
    const int i = ilist[ii];
    const int *jlist = firstneigh[i];
    int count = 0;
    for (int jj = 0; jj < numneigh[i]; jj++) {
      const int j = jlist[jj] & NEIGHMASK;
      const double dx = x[j][0] - x[i][0], dy = x[j][1] - x[i][1], dz = x[j][2] - x[i][2];
      count += (dx * dx + dy * dy + dz * dz < cutsq_model);
    }
    edge_count_[ii + 1] = count;
  }
  edge_count_[0] = 0;
  for (int ii = 0; ii < inum; ii++) edge_count_[ii + 1] += edge_count_[ii];
  nedges = edge_count_[inum];
  if (nedges > max_edges_) {
    std::string message = "TRACE/AOT: edge count " + std::to_string(nedges) + " exceeds the compiled capacity of " +
                          std::to_string(max_edges_) + ". Re-export with a larger --max-edges.";
    error->one(FLERR, message.c_str());
  }
  int64_t *edges = host_edges_t_.data_ptr<int64_t>();
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
  for (int ii = 0; ii < inum; ii++) {
    const int i = ilist[ii];
    const int *jlist = firstneigh[i];
    int64_t e = edge_count_[ii];
    for (int jj = 0; jj < numneigh[i]; jj++) {
      const int j = jlist[jj] & NEIGHMASK;
      const double dx = x[j][0] - x[i][0], dy = x[j][1] - x[i][1], dz = x[j][2] - x[i][2];
      if (dx * dx + dy * dy + dz * dz >= cutsq_model) continue;
      edges[e] = j;                  // sender
      edges[max_edges_ + e] = i;     // receiver
      e++;
    }
  }

  }   // host edge filter
  lap(1);
  // ---- pad exactly as transformers_ace.aot.pad_lammps_inputs ----
  // Padded atoms: species 1, zero mask. The last padding atom sits at
  // (2 r_c, 0, 0) and the one before it at the origin, so every padded edge has
  // length 2 r_c and the compact envelope gives f_c = 0 identically.
  float *pos = host_pos_t_.data_ptr<float>();
  // 2026-11-27: species follow the atom types, which may change without a list rebuild (fix atom/swap swaps types
  // and calls compute() with neighbor->ago != 0). One comparison over nall types per step; re-sent only on a change.
  bool species_changed = topology_changed || static_cast<int>(cached_type_.size()) != nall;
  for (int i = 0; i < nall && !species_changed; i++) species_changed = type[i] != cached_type_[i];
  if (species_changed) cached_type_.assign(type, type + nall);
  if (species_changed) {
    int64_t *zs = host_z_t_.data_ptr<int64_t>();
    float *mask = host_mask_t_.data_ptr<float>();
    std::fill(zs, zs + max_atoms_, int64_t(1));
    std::fill(mask, mask + max_atoms_, 0.0f);
    for (int i = 0; i < nall; i++) zs[i] = lammps_type_to_z_[type[i]];
    // Only owned atoms contribute to the extensive energy; ghosts are their
    // periodic images and would double count.
    for (int i = 0; i < nlocal; i++) mask[i] = 1.0f;
    if (!device_edges_mode_) std::fill(pos, pos + 3 * max_atoms_, 0.0f);   // device mode fills pos itself, above
    device_z_.copy_(host_z_t_, true);
    device_mask_.copy_(host_mask_t_, true);
  }
  if (!device_edges_mode_) {
  int64_t *edges = host_edges_t_.data_ptr<int64_t>();
  float *dl = host_delta_t_.data_ptr<float>();
  float inv[9];
  inverse_cell_f32(inv);
  if (topology_changed) std::fill(dl, dl + 3 * max_atoms_, 0.0f);
  for (int i = 0; i < nall; i++) {
    double d[3];
    for (int k = 0; k < 3; k++) {
      const float p = static_cast<float>(x[i][k]);
      pos[3 * i + k] = p;
      d[k] = x[i][k] - static_cast<double>(p);   // rounding residual (2026-11-24)
    }
    for (int k = 0; k < 3; k++)                   // phi = delta @ inverse(cell32)
      dl[3 * i + k] = static_cast<float>(d[0] * inv[k] + d[1] * inv[3 + k] + d[2] * inv[6 + k]);
  }
  pos[3 * (max_atoms_ - 1) + 0] = static_cast<float>(2.0 * cutoff_);
  // Padding edges: only the tail beyond this step's edges, which may have shrunk since the last step.
  for (int64_t e = nedges; e < std::max<int64_t>(nedges, cached_nedges_); e++) {
    edges[e] = max_atoms_ - 1;                 // sender
    edges[max_edges_ + e] = max_atoms_ - 2;    // receiver
  }
  if (topology_changed) {
    for (int64_t e = nedges; e < max_edges_; e++) {
      edges[e] = max_atoms_ - 1;
      edges[max_edges_ + e] = max_atoms_ - 2;
    }
  }
  }   // host positions and padding edges
  if (nedges >= 0) cached_nedges_ = nedges;
  cached_nall_ = nall;
  cached_nlocal_ = nlocal;
  lap(2);
  if (!device_edges_mode_) {
    device_pos_.copy_(host_pos_t_, true);
    device_edges_.copy_(host_edges_t_, true);
    if (!float32_edges_legacy_) device_delta_.copy_(host_delta_t_, true);
  }
  // 2026-11-24: per-edge float32 rounding correction in the shift input (see the header). With the sync-free filter
  // the count is not known yet, so every slot is written (padding edges join padding rows, whose residual is zero).
  if (!float32_edges_legacy_) write_edge_shift(nedges >= 0 ? nedges : max_edges_);
  auto z_t = device_z_;
  auto pos_t = device_pos_;
  auto mask_t = device_mask_;
  auto edge_t = device_edges_;
  torch::Tensor cell_t;
  if (cuda_graph_mode_) {
    device_cell_.copy_(cell_tensor());
    cell_t = device_cell_;
  } else {
    cell_t = cell_tensor().to(device_);
  }

  // The compiled program already contains the derivative graph, so no autograd
  // is needed here. It returns (energy, forces, virial) with virial already in
  // the LAMMPS convention W = -V sigma, including the one-half on shear terms.
  std::vector<at::Tensor> inputs = {z_t,          pos_t,          cell_t, edge_t,
                                    device_shift_, device_strain_, mask_t};
  lap(3);
  std::vector<at::Tensor> outputs;
  try {
    if (!cuda_graph_mode_) {
      outputs = loader_->run(inputs);
#ifdef TRACE_AOT_CUDA
    } else if (graph_) {
      graph_->replay();
      outputs = graph_outputs_;
    } else if (graph_warmups_ < 2) {
      // Plain calls on the graph's stream first: the first call initialises the package (constants, kernels).
      outputs = loader_->run(inputs, graph_stream_->stream());
      graph_warmups_++;
    } else {
      graph_stream_->synchronize();
      graph_ = std::make_unique<at::cuda::CUDAGraph>();
      graph_->capture_begin();
      graph_outputs_ = loader_->run(inputs, graph_stream_->stream());
      graph_->capture_end();
      graph_->replay();               // capture records, it does not execute
      outputs = graph_outputs_;
#endif
    }
  } catch (const std::exception &err) {
    std::string message = std::string("TRACE/AOT model execution failed: ") + err.what();
    error->one(FLERR, message.c_str());
  }
  if (outputs.size() < 3) error->one(FLERR, "TRACE/AOT model returned fewer than three tensors");
  lap(4);

  const auto energy = outputs[0].detach().to(torch::kCPU);
  // Only the nall real rows (local + ghost) are read below; padding rows are not copied back.
  const auto forces = outputs[1].detach().narrow(0, 0, nall).to(torch::kCPU);
  if (pending_count_check_) {                  // the asynchronous count copy completed with the synchronising copy above
    pending_count_check_ = false;
    const int64_t counted = host_count_.data_ptr<int64_t>()[0];
    if (counted > max_edges_) {
      std::string message = "TRACE/AOT: edge count " + std::to_string(counted) + " exceeds the compiled capacity of " +
                            std::to_string(max_edges_) + ". Re-export with a larger --max-edges.";
      error->one(FLERR, message.c_str());
    }
  }
  const auto virial_t = outputs[2].detach().to(torch::kCPU);

  lap(5);
  auto force_acc = forces.accessor<float, 2>();
  if (comm->nprocs == 1) {
    for (int i = 0; i < nall; i++) {
      const int owner = force_owner[i];
      if (owner < 0) continue;
      f[owner][0] += force_acc[i][0];
      f[owner][1] += force_acc[i][1];
      f[owner][2] += force_acc[i][2];
    }
  } else {
    for (int i = 0; i < nall; i++) {
      f[i][0] += force_acc[i][0];
      f[i][1] += force_acc[i][1];
      f[i][2] += force_acc[i][2];
    }
  }

  eng_vdwl = energy.item<double>();
  if (debug_energy_)
    fprintf(stderr, "TRACE-E rank %d step %ld ago %d nall %d energy %.10f\n", comm->me, (long) update->ntimestep,
            neighbor->ago, nall, eng_vdwl);
  lap(6);

  if (vflag) {
    auto v = virial_t.accessor<float, 1>();
    for (int k = 0; k < 6; k++) virial[k] += v[k];
  }
}

#endif    // TRACE_AOT_LOADER
