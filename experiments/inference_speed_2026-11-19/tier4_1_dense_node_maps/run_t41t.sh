#!/bin/bash
set -u
B=$HOME/pa483/trace-speed/lammps_bench; PY=$HOME/venvs/trace-elec/bin/python; LMP=$HOME/pa483/lammps-trace/build-aot/lmp
CK=$HOME/pa483/trace-speed/training/h100_run/model_h100.pt; H=$HOME/pa483/symmetrix-h2h
export TORCHINDUCTOR_CACHE_DIR=$HOME/pa483/trace-speed/inductor_cache PYTHONUNBUFFERED=1 OMP_NUM_THREADS=6
exp() { (cd $HOME/pa483/trace-speed && PYTHONPATH=$HOME/pa483/trace-speed $PY -m transformers_ace.aot_deploy --checkpoint $CK --output $B/pkg/$1.pt2 --type-map $2 --max-atoms $3 --max-edges $4 --max-local $5 $6 --device cuda) > $B/pkg/$1.export.log 2>&1 || echo "EXPORT FAILED $1"; }
cd $H/run
cd $HOME/pa483/trace-speed && env PYTHONPATH=$HOME/pa483/trace-speed $PY tools/speed/bench_aot.py $CK t41t_pc10.json inputs/cspbi3_10240.pt inputs/cspbi3_20480.pt --label t41t --species 55 82 53 --fold-attention --share-radial-basis --local-rows --spline-knots 1024 --dense-node-maps > t41t_pc10.log 2>&1
exp d41t_10k "Cs Pb I" 18432 217088 10240 "--dense-node-maps"
exp d41t_20k "Cs Pb I" 32768 425984 20480 "--dense-node-maps"
exp d41t_water "H O" 28672 1114112 11664 "--dense-node-maps"
exp d41tspl_10k "Cs Pb I" 18432 217088 10240 "--dense-node-maps --spline-knots 1024"
exp d41tspl_20k "Cs Pb I" 32768 425984 20480 "--dense-node-maps --spline-knots 1024"
exp d41tspl_water "H O" 28672 1114112 11664 "--dense-node-maps --spline-knots 1024"
cd $H/run
for v in d41t d41tspl; do
  $LMP -in in.cspbi3 -var rx 1 -var ps transformers_ace/aot -var model $B/pkg/${v}_10k.pt2 -log log.t41t_${v}_cspbi3_10k > out.t41t_${v}_cspbi3_10k 2>&1 || echo FAILED
  $LMP -in in.cspbi3 -var rx 2 -var ps transformers_ace/aot -var model $B/pkg/${v}_20k.pt2 -log log.t41t_${v}_cspbi3_20k > out.t41t_${v}_cspbi3_20k 2>&1 || echo FAILED
  $LMP -in in.water -var ps transformers_ace/aot -var model $B/pkg/${v}_water.pt2 -log log.t41t_${v}_water_12k > out.t41t_${v}_water_12k 2>&1 || echo FAILED
done
echo ALL DONE
