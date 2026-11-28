set -u
R=/home/bp443/pa483/tmp/e2e; cd $R
K=/home/bp443/pa483/lammps-trace/build-kk-aot/lmp; L=/home/bp443/pa483/lammps-trace/build-aot/lmp
KK="-k on g 1 -sf kk -pk kokkos newton on neigh half"; export OMP_NUM_THREADS=2
B=/home/bp443/pa483/trace-speed/lammps_bench/pkg; T=/home/bp443/pa483/tmp/t5; W=/home/bp443/pa483/water_bench
echo "start $(date -u +%T) apps:[$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)]"
run() {  # dir types pkg tagsuffix
  local D=$1 types=$2 cur=$3 s51=$4 suf=$5
  for f in $D/*.data; do name=$(basename $f .data)
    for tag in kk_cur kk_s51 cpu_cur cpu_s51; do
      case $tag in *cur) pk=$cur;; *) pk=$s51;; esac
      case $tag in kk*) exe="$K $KK";; *) exe=$L;; esac
      $exe -in in.e2e -var data $f -var ps transformers_ace/aot -var model $pk -var types "$types" -var out $D/f.$tag$suf.$name -log $D/log.$tag$suf.$name > $D/out.$tag$suf.$name 2>&1 || echo "FAIL $tag$suf $D $name"
    done
  done
}
run e2e_trans "H O" $W/w1_water.pt2 $T/s51_water.pt2 _fix
TRACE_AOT_FLOAT32_EDGES=1 run e2e_trans "H O" $W/w1_water.pt2 $T/s51_water.pt2 _legacy
run e2e_water "H O" $W/w1_water.pt2 $T/s51_water.pt2 _fix
run e2e_cs_CPI "Cs Pb I" $B/d416_10k.pt2 $T/s51_10k.pt2 _fix
run e2e_cs_CPIrattled "Cs Pb I" $B/d416_10k.pt2 $T/s51_10k.pt2 _fix
echo "end $(date -u +%T) apps:[$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)]"
echo ALLDONE
