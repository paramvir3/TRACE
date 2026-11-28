#!/bin/bash
# LAMMPS MD benchmark of the TRACE AOT pair style: old program (origin/main) vs new (T1-T6), CsPbI3 NVE.
set -u
B=$HOME/pa483/trace-speed/lammps_bench; PY=$HOME/venvs/trace-elec/bin/python; LMP=$HOME/pa483/lammps-trace/build-aot/lmp
CK=$HOME/pa483/trace-speed/training/h100_run/model_h100.pt
export TORCHINDUCTOR_CACHE_DIR=$HOME/pa483/trace-speed/inductor_cache PYTHONUNBUFFERED=1
mkdir -p $B/pkg
exp() { # code_dir label max_atoms max_edges [max_local]
  local extra=""; [ -n "${5:-}" ] && extra="--max-local $5"
  (cd $1 && PYTHONPATH=$1 $PY -m transformers_ace.aot_deploy --checkpoint $CK --output $B/pkg/$2.pt2 --type-map Cs Pb I \
     --max-atoms $3 --max-edges $4 --device cuda $extra) > $B/pkg/$2.export.log 2>&1 || echo "EXPORT FAILED $2"
}
exp $HOME/pa483/trace-speed-main old_10k 18432 217088
exp $HOME/pa483/trace-speed       new_10k 18432 217088 10240
exp $HOME/pa483/trace-speed-main old_20k 32768 425984
exp $HOME/pa483/trace-speed       new_20k 32768 425984 20480
cd $B/run
for s in 10k 20k; do
  rx=1; [ $s = 20k ] && rx=2
  for v in old new; do
    [ -f $B/pkg/${v}_$s.pt2 ] || continue
    $LMP -in in.scale -var style aot -var model $B/pkg/${v}_$s.pt2 -var rx $rx -var ry 1 -log log.${v}_$s > out.${v}_$s 2>&1 || echo "LAMMPS FAILED ${v}_$s"
  done
done
echo ALL DONE
