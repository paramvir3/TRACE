#!/bin/bash
set -u
B=$HOME/pa483/trace-speed/lammps_bench; PY=$HOME/venvs/trace-elec/bin/python; LMP=$HOME/pa483/lammps-trace/build-aot/lmp
CK=$HOME/pa483/trace-speed/training/h100_run/model_h100.pt; H=$HOME/pa483/symmetrix-h2h
export TORCHINDUCTOR_CACHE_DIR=$HOME/pa483/trace-speed/inductor_cache PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6
exp() { (cd $HOME/pa483/trace-speed && PYTHONPATH=$HOME/pa483/trace-speed $PY -m transformers_ace.aot_deploy --checkpoint $CK --output $B/pkg/$1.pt2 --type-map $2 --max-atoms $3 --max-edges $4 --max-local $5 $6 --device cuda) > $B/pkg/$1.export.log 2>&1 || echo "EXPORT FAILED $1"; }
cd $H/run
exp d41_10k "Cs Pb I" 18432 217088 10240 "--dense-node-maps"
exp d41_20k "Cs Pb I" 32768 425984 20480 "--dense-node-maps"
exp d41_water "H O" 28672 1114112 11664 "--dense-node-maps"
exp d41spl_10k "Cs Pb I" 18432 217088 10240 "--dense-node-maps --spline-knots 1024"
exp d41spl_20k "Cs Pb I" 32768 425984 20480 "--dense-node-maps --spline-knots 1024"
exp d41spl_water "H O" 28672 1114112 11664 "--dense-node-maps --spline-knots 1024"
cd $H/run
for v in d41 d41spl; do
  $LMP -in in.cspbi3 -var rx 1 -var ps transformers_ace/aot -var model $B/pkg/${v}_10k.pt2 -log log.t41_${v}_cspbi3_10k > out.t41_${v}_cspbi3_10k 2>&1 || echo FAILED
  $LMP -in in.cspbi3 -var rx 2 -var ps transformers_ace/aot -var model $B/pkg/${v}_20k.pt2 -log log.t41_${v}_cspbi3_20k > out.t41_${v}_cspbi3_20k 2>&1 || echo FAILED
  $LMP -in in.water -var ps transformers_ace/aot -var model $B/pkg/${v}_water.pt2 -log log.t41_${v}_water_12k > out.t41_${v}_water_12k 2>&1 || echo FAILED
done
echo ALL DONE
