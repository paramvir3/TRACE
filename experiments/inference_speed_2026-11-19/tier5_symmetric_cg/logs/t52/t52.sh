# Tier 5.2 (2026-11-24): export, accuracy, timing of --merged-value-out against the s51 packages. Starts only on an
# empty GPU; every timing line records the GPU's processes.
set -u
O=/home/bp443/pa483/tmp/t52; mkdir -p $O; cd /home/bp443/pa483/trace-speed
export PYTHONPATH=. TORCHINDUCTOR_CACHE_DIR=$HOME/pa483/cache/inductor TRITON_CACHE_DIR=$HOME/pa483/cache/triton TRACE_CG_CACHE=$HOME/pa483/cache/trace_cg PYTHONUNBUFFERED=1
P=~/venvs/trace-elec/bin/python; W=/home/bp443/pa483/water_bench; T=/home/bp443/pa483/tmp/t5; R=/home/bp443/pa483/tmp/acc
apps() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' '; }
until [ -z "$(apps)" ]; do sleep 300; done
echo "$(date -u +%T) start"
F="--dense-node-maps --spline-knots 1024 --fuse-edges --generated-cg --fused-node-chain --fused-attention --symmetric-cg --merged-value-out --cg-strategy auto"
$P -m transformers_ace.aot_deploy --checkpoint training/h100_run/model_h100.pt --output $O/s52_10k.pt2 --type-map Cs Pb I --max-atoms 18432 --max-edges 217088 --max-local 10240 $F --device cuda > $O/s52_10k.export.log 2>&1 || echo FAIL export 10k
$P -m transformers_ace.aot_deploy --checkpoint training/h100_run/model_h100.pt --output $O/s52_20k.pt2 --type-map Cs Pb I --max-atoms 32768 --max-edges 425984 --max-local 20480 $F --device cuda > $O/s52_20k.export.log 2>&1 || echo FAIL export 20k
$P -m transformers_ace.aot_deploy --checkpoint $W/water_ccsd_june_projected.pt --output $O/s52_water.pt2 --type-map H O --max-atoms 28672 --max-edges 1114112 --max-local 11664 $F --device cuda > $O/s52_water.export.log 2>&1 || echo FAIL export water
grep -h "verify" $O/s52_*.export.log
echo "== s52 vs s57"
$P tools/speed/compare_packages.py $O/s52_10k.pt2 /home/bp443/pa483/tmp/t57/s57_10k.pt2 inputs/cspbi3_10240.pt 6.0 18432 217088 2>&1 | grep -i relative
$P tools/speed/compare_packages.py $O/s52_water.pt2 /home/bp443/pa483/tmp/t57/s57_water.pt2 inputs/water_11664.pt 6.0 28672 1114112 2>&1 | grep -i relative
echo "== vs exact float64"
$P tools/speed/compare_with_exact.py $O/s52_10k.pt2 18432 217088 6.0 $R/cspbi3/*.pt 2>&1 | grep -v -i warn
$P tools/speed/compare_with_exact.py $O/s52_water.pt2 28672 1114112 6.0 $R/water/*.pt 2>&1 | grep -v -i warn
cd /home/bp443/pa483/symmetrix-h2h/run
LT=/home/bp443/pa483/lammps-trace; KK="-k on g 1 -sf kk -pk kokkos newton on neigh half"; export OMP_NUM_THREADS=2
for rep in 1 2 3; do for sys in cs10k cs20k water; do
  case $sys in cs10k) a="-in in.cspbi3 -var rx 1"; s=10k;; cs20k) a="-in in.cspbi3 -var rx 2"; s=20k;; water) a="-in $W/in.water.t"; s=water;; esac
  for style in kk cpu; do for tag in s57 s52; do
    case $style in kk) exe="$LT/build-kk-aot/lmp $KK";; cpu) exe=$LT/build-aot/lmp;; esac
    pk=/home/bp443/pa483/tmp/t57/s57_$s.pt2; [ $tag = s52 ] && pk=$O/s52_$s.pt2
    lg=$O/log.${style}_${tag}_${sys}_r$rep
    $exe $a -var ps transformers_ace/aot -var model $pk -log $lg > $lg.out 2>&1 || echo "FAIL $style $tag $sys"
    echo "rep$rep $sys $style $tag $(grep '^Loop time' $lg | tail -1 | awk '{print $4}') E0=$(grep -A1 -E 'Step +(Temp|PotEng)' $lg | sed -n 2p | awk '{print $3}') apps:[$(apps)]"
  done; done
done; done
echo ALLDONE
