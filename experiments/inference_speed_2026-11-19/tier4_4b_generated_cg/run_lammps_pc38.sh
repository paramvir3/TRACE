#!/bin/bash
# LAMMPS MD on pc38 (GPU otherwise idle at launch): TRACE 4.3a (d43aspl) vs 4.4b+4.5 (d45) vs Symmetrix-MACE float32 and
# float32-mixed, same inputs as head_to_head_symmetrix. Each run logs the GPU process list before and after.
set -u
B=$HOME/pa483/trace-speed/lammps_bench; PY=$HOME/venvs/trace-elec/bin/python; LMP=$HOME/pa483/lammps-trace/build-aot/lmp
CK=$HOME/pa483/trace-speed/training/h100_run/model_h100.pt; H=$HOME/pa483/symmetrix-h2h; M=$H/models
SL=$H/lammps-sym/build-kk/lmp; KK="-k on g 1 -sf kk -pk kokkos newton on neigh half"
export TORCHINDUCTOR_CACHE_DIR=$HOME/pa483/cache/inductor TRITON_CACHE_DIR=$HOME/pa483/cache/triton TRACE_CG_CACHE=$HOME/pa483/cache/trace_cg PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6
gpu() { echo "   gpu-apps $1: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')"; }
exp() { (cd $HOME/pa483/trace-speed && PYTHONPATH=$HOME/pa483/trace-speed $PY -m transformers_ace.aot_deploy --checkpoint $CK --output $B/pkg/$1.pt2 --type-map $2 --max-atoms $3 --max-edges $4 --max-local $5 $6 --device cuda) > $B/pkg/$1.export.log 2>&1 || echo "EXPORT FAILED $1"; }
exp d45_10k "Cs Pb I" 18432 217088 10240 "--dense-node-maps --spline-knots 1024 --fuse-edges --generated-cg"
exp d45_20k "Cs Pb I" 32768 425984 20480 "--dense-node-maps --spline-knots 1024 --fuse-edges --generated-cg"
exp d45_water "H O" 28672 1114112 11664 "--dense-node-maps --spline-knots 1024 --fuse-edges --generated-cg"
cd $H/run
run() { name=$1; shift; echo "== $name"; gpu before; "$@" -log log.p38_$name > out.p38_$name 2>&1 || echo "FAILED $name"; gpu after; grep -E "^Loop time|Performance" log.p38_$name; }
for v in d43aspl d45; do
  run trace_${v}_cspbi3_10k $LMP -in in.cspbi3 -var rx 1 -var ps transformers_ace/aot -var model $B/pkg/${v}_10k.pt2
  run trace_${v}_cspbi3_20k $LMP -in in.cspbi3 -var rx 2 -var ps transformers_ace/aot -var model $B/pkg/${v}_20k.pt2
  run trace_${v}_water_12k  $LMP -in in.water -var ps transformers_ace/aot -var model $B/pkg/${v}_water.pt2
done
for v in float32 float32-mixed; do
  run sym_${v}_cspbi3_10k $SL $KK -in in.cspbi3 -var rx 1 -var ps symmetrix/mace/foundation/$v -var model $M/mace-mp-0b3-medium-53-55-82.json
  run sym_${v}_cspbi3_20k $SL $KK -in in.cspbi3 -var rx 2 -var ps symmetrix/mace/foundation/$v -var model $M/mace-mp-0b3-medium-53-55-82.json
  run sym_${v}_water_12k  $SL $KK -in in.water -var ps symmetrix/mace/foundation/$v -var model $M/mace-mp-0b3-medium-1-8.json
done
echo ALLDONE
