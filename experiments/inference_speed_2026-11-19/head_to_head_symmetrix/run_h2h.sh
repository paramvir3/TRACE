#!/bin/bash
set -u
D=$HOME/pa483/symmetrix-h2h; cd $D/run
TL=$HOME/pa483/lammps-trace/build-aot/lmp; SL=$D/lammps-sym/build-kk/lmp; KK="-k on g 1 -sf kk -pk kokkos newton on neigh half"
TP=$HOME/pa483/trace-speed/lammps_bench/pkg; M=$D/models
run() { "$@" > out.$name 2>&1 || echo "FAILED $name"; }
name=trace_cspbi3_10k;            run $TL -in in.cspbi3 -var rx 1 -var ps transformers_ace/aot -var model $TP/new_10k.pt2 -log log.$name
name=trace_cspbi3_20k;            run $TL -in in.cspbi3 -var rx 2 -var ps transformers_ace/aot -var model $TP/new_20k.pt2 -log log.$name
for v in float32 float32-mixed; do
  name=sym_${v}_cspbi3_10k;       run $SL $KK -in in.cspbi3 -var rx 1 -var ps symmetrix/mace/foundation/$v -var model $M/mace-mp-0b3-medium-53-55-82.json -log log.$name
  name=sym_${v}_cspbi3_20k;       run $SL $KK -in in.cspbi3 -var rx 2 -var ps symmetrix/mace/foundation/$v -var model $M/mace-mp-0b3-medium-53-55-82.json -log log.$name
  name=sym_${v}_water_12k;        run $SL $KK -in in.water -var ps symmetrix/mace/foundation/$v -var model $M/mace-mp-0b3-medium-1-8.json -log log.$name
done
name=trace_water_12k;             run $TL -in in.water -var ps transformers_ace/aot -var model $D/trace_pkg/trace_water_12k.pt2 -log log.$name
echo ALL DONE
