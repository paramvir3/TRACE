# Tier 5.0 profile and 5.1 export + timing (2026-11-24). Starts only when pc38's GPU has no compute process
# (checked twice, 2 min apart); every timing line records the GPU's processes.
set -u
O=/home/bp443/pa483/tmp/t5; mkdir -p $O; cd /home/bp443/pa483/trace-speed
export PYTHONPATH=. TORCHINDUCTOR_CACHE_DIR=$HOME/pa483/cache/inductor TRITON_CACHE_DIR=$HOME/pa483/cache/triton TRACE_CG_CACHE=$HOME/pa483/cache/trace_cg PYTHONUNBUFFERED=1
P=~/venvs/trace-elec/bin/python; B=/home/bp443/pa483/trace-speed/lammps_bench/pkg; W=/home/bp443/pa483/water_bench
K=/home/bp443/pa483/lammps-trace/build-kk-aot/lmp; KK="-k on g 1 -sf kk -pk kokkos newton on neigh half"; export OMP_NUM_THREADS=2
NSYS=/usr/local/cuda-13.4/bin/nsys
apps() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' '; }
until [ -z "$(apps)" ]; do sleep 300; done; sleep 120; until [ -z "$(apps)" ]; do sleep 300; done
echo "$(date -u +%T) GPU empty, start"
F="--dense-node-maps --spline-knots 1024 --fuse-edges --generated-cg --fused-node-chain --fused-attention --symmetric-cg"
$P -m transformers_ace.aot_deploy --checkpoint training/h100_run/model_h100.pt --output $O/s51_10k.pt2 --type-map Cs Pb I --max-atoms 18432 --max-edges 217088 --max-local 10240 $F --device cuda > $O/s51_10k.export.log 2>&1 || echo FAIL export 10k
$P -m transformers_ace.aot_deploy --checkpoint training/h100_run/model_h100.pt --output $O/s51_20k.pt2 --type-map Cs Pb I --max-atoms 32768 --max-edges 425984 --max-local 20480 $F --device cuda > $O/s51_20k.export.log 2>&1 || echo FAIL export 20k
$P -m transformers_ace.aot_deploy --checkpoint $W/water_ccsd_june_projected.pt --output $O/s51_water.pt2 --type-map H O --max-atoms 28672 --max-edges 1114112 --max-local 11664 $F --device cuda > $O/s51_water.export.log 2>&1 || echo FAIL export water
echo "$(date -u +%T) exports done"; grep -h -i "verif" $O/s51_*.export.log | tail -6
cd /home/bp443/pa483/symmetrix-h2h/run
# 5.0: Nsight Systems on the whole Kokkos MD run (30 warm-up + 100 steps), current packages
for sys in cs10k water; do
  case $sys in cs10k) a="-in in.cspbi3 -var rx 1"; pk=$B/d416_10k.pt2;; water) a="-in $W/in.water.t"; pk=$W/w1_water.pt2;; esac
  $NSYS profile -t cuda,nvtx,osrt -o $O/prof50_$sys --force-overwrite true --export sqlite $K $KK $a -var ps transformers_ace/aot -var model $pk -log $O/log.prof50_$sys > $O/out.prof50_$sys 2>&1 || echo FAIL nsys $sys
  $NSYS stats -r cuda_gpu_kern_sum --format csv -o $O/prof50_$sys $O/prof50_$sys.sqlite > /dev/null 2>&1
  echo "$(date -u +%T) prof50 $sys loop=$(grep '^Loop time' $O/log.prof50_$sys | tail -1 | awk '{print $4}') apps:[$(apps)]"
done
# 5.1: interleaved MD timing, current (d416 / w1) vs symmetric (s51), 3 repeats
for rep in 1 2 3; do for sys in cs10k cs20k water; do
  case $sys in cs10k) a="-in in.cspbi3 -var rx 1"; cur=$B/d416_10k.pt2;; cs20k) a="-in in.cspbi3 -var rx 2"; cur=$B/d416_20k.pt2;; water) a="-in $W/in.water.t"; cur=$W/w1_water.pt2;; esac
  for tag in cur s51; do
    pk=$cur; [ $tag = s51 ] && pk=$O/s51_$sys.pt2
    lg=$O/log.t_${tag}_${sys}_r$rep
    $K $KK $a -var ps transformers_ace/aot -var model $pk -log $lg > $lg.out 2>&1 || echo FAIL $tag $sys
    echo "rep$rep $sys $tag $(grep '^Loop time' $lg | tail -1 | awk '{print $4}') E0=$(grep -A1 -E 'Step +(Temp|PotEng)' $lg | sed -n 2p | awk '{print $3}') apps:[$(apps)] load:$(cut -d' ' -f1 /proc/loadavg)"
  done
done; done
cd /home/bp443/pa483/trace-speed
$P tools/speed/compare_packages.py $O/s51_10k.pt2 $B/d416_10k.pt2 inputs/cspbi3_10240.pt 6.0 18432 217088 2>&1 | grep -i relative
$P tools/speed/compare_packages.py $O/s51_water.pt2 $W/w1_water.pt2 inputs/water_11664.pt 6.0 28672 1114112 2>&1 | grep -i relative
echo ALLDONE
