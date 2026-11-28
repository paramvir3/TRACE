#!/bin/bash
# Tier 4.7 (CUDA graph replay in the pair style) and 4.8 (receiver-major edge sums), 2026-11-19. Run on a free GPU.
set -u
cd $HOME/pa483/trace-speed
export PYTHONPATH=. TORCHINDUCTOR_CACHE_DIR=$HOME/pa483/cache/inductor TRITON_CACHE_DIR=$HOME/pa483/cache/triton TRACE_CG_CACHE=$HOME/pa483/cache/trace_cg PYTHONUNBUFFERED=1
P=~/venvs/trace-elec/bin/python; B=$HOME/pa483/trace-speed/lammps_bench; CK=$HOME/pa483/trace-speed/training/h100_run/model_h100.pt
LMP=$HOME/pa483/lammps-trace/build-aot/lmp; R=$HOME/pa483/symmetrix-h2h/run; O=$HOME/pa483/tmp/q47
mkdir -p $O $HOME/pa483/tmp/pkg47
gpu() { echo "   gpu-apps $1: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')"; }
echo "== host $(hostname)"; gpu start
echo "== model benchmark: B vs B + csr"; gpu before
COMMON="--fold-attention --share-radial-basis --local-rows --spline-knots 1024 --dense-node-maps --fuse-edges --generated-cg --workdir $HOME/pa483/tmp/pkg47"
$P tools/speed/bench_aot.py $CK $O/csr_cs.json inputs/cspbi3_10240.pt inputs/cspbi3_20480.pt --label q47csr --species 55 82 53 $COMMON --csr-edges > $O/csr_cs.log 2>&1
$P tools/speed/bench_aot.py $CK $O/csr_w.json inputs/water_11664.pt --label q47csrw --species 1 8 $COMMON --csr-edges > $O/csr_w.log 2>&1
gpu after
python3 - $O <<'PY'
import json, sys, glob
for f in sorted(glob.glob(sys.argv[1] + "/*.json")):
    for r in json.load(open(f))["runs"]:
        print(f.split("/")[-1], r["n_local"], "aot %.2f ms" % r["aot"]["median_ms"], "F %.1e V %.1e" % (r["verify"]["forces"]["rel"], r["verify"]["virial"]["rel"]))
PY
echo "== export LAMMPS packages with csr"
exp() { (cd $HOME/pa483/trace-speed && $P -m transformers_ace.aot_deploy --checkpoint $CK --output $B/pkg/$1.pt2 --type-map $2 --max-atoms $3 --max-edges $4 --max-local $5 $6 --device cuda) > $B/pkg/$1.export.log 2>&1 || echo "EXPORT FAILED $1"; }
F="--dense-node-maps --spline-knots 1024 --fuse-edges --generated-cg --csr-edges"
exp d48_10k "Cs Pb I" 18432 217088 10240 "$F"
exp d48_20k "Cs Pb I" 32768 425984 20480 "$F"
exp d48_water "H O" 28672 1114112 11664 "$F"
echo "== LAMMPS MD (ms/step = Loop time / 100)"
cd $R; export OMP_NUM_THREADS=6
run() { name=$1; shift; gpu "before $name"; "$@" -log log.q47_$name > out.q47_$name 2>&1 || echo "FAILED $name"; echo "$name $(grep '^Loop time' log.q47_$name | tail -1 | cut -c1-40)"; }
for v in d45 d48; do for g in 0; do
  run ${v}_g${g}_cs10k $LMP -in in.cspbi3 -var rx 1 -var ps transformers_ace/aot -var model $B/pkg/${v}_10k.pt2
  run ${v}_g${g}_cs20k $LMP -in in.cspbi3 -var rx 2 -var ps transformers_ace/aot -var model $B/pkg/${v}_20k.pt2
  run ${v}_g${g}_water $LMP -in in.water -var ps transformers_ace/aot -var model $B/pkg/${v}_water.pt2
done; done
unset TRACE_AOT_CUDA_GRAPH
gpu end
echo ALLDONE
