# Common settings on the H100 (vast.ai, 2026-11-28). Sourced by every script.
R=/root/trace-h100; SRC=$R/src; IN=$R/inputs; PKG=$R/pkg; OUT=$R/out
P=/root/venv/bin/python
LK=$R/lammps/build-kk-aot/lmp; LC=$R/lammps/build-aot/lmp
KK="-k on g 1 -sf kk -pk kokkos newton on neigh half"
# hwloc (inside Open MPI) probes X displays; in this container :6 = TCP 6006 is the caddy proxy, which never answers,
# so every mpirun waited ~120 s at start-up (2026-11-28, strace). The GL probe is turned off.
export HWLOC_COMPONENTS=-gl
export PYTHONPATH=$SRC PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
export TORCHINDUCTOR_CACHE_DIR=$R/cache/inductor TRITON_CACHE_DIR=$R/cache/triton TRACE_CG_CACHE=$R/cache/trace_cg
# The README's export flags (README, "Kokkos pair style"; G-2b is the code default since 2026-11-25).
F="--dense-node-maps --spline-knots 1024 --fuse-edges --generated-cg --fused-node-chain --fused-attention --symmetric-cg --merged-value-out --cg-strategy auto --fused-softmax"
MPI="mpirun --allow-run-as-root --timeout 3600 --bind-to none -x OMP_NUM_THREADS -np 1"
ulimit -n 65536
mkdir -p $PKG $OUT
apps() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' '; }
# peak GPU memory (MiB) of a command: sample nvidia-smi every 100 ms
peakmem() { local f=$1; shift; nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 100 > $f.mem 2>/dev/null & local s=$!
  "$@"; local rc=$?; kill $s 2>/dev/null; wait $s 2>/dev/null; echo "peak_MiB=$(sort -n $f.mem | tail -1)" >> $f.mem; return $rc; }
