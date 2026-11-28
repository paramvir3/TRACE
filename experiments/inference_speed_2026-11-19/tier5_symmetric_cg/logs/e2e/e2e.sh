set -u
R=/home/bp443/pa483/tmp/e2e; cd $R
K=/home/bp443/pa483/lammps-trace/build-kk-aot/lmp; L=/home/bp443/pa483/lammps-trace/build-aot/lmp
KK="-k on g 1 -sf kk -pk kokkos newton on neigh half"; export OMP_NUM_THREADS=2
B=/home/bp443/pa483/trace-speed/lammps_bench/pkg; T=/home/bp443/pa483/tmp/t5; W=/home/bp443/pa483/water_bench
echo "apps:[$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)]"
for sys in cs_CPI cs_CPIrattled water; do
  case $sys in water) D=e2e_water; types="H O"; cur=$W/w1_water.pt2; s51=$T/s51_water.pt2;; *) D=e2e_$sys; types="Cs Pb I"; cur=$B/d416_10k.pt2; s51=$T/s51_10k.pt2;; esac
  for f in $D/*.data; do name=$(basename $f .data)
    for tag in kk_cur kk_s51 cpu_cur cpu_s51; do
      case $tag in *cur) pk=$cur;; *) pk=$s51;; esac
      case $tag in kk*) exe="$K $KK"; ps=transformers_ace/aot;; *) exe=$L; ps=transformers_ace/aot;; esac
      $exe -in in.e2e -var data $f -var ps $ps -var model $pk -var types "$types" -var out $D/f.$tag.$name -log $D/log.$tag.$name > $D/out.$tag.$name 2>&1 || echo "FAIL $tag $sys $name"
    done
  done
done
echo "apps:[$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)]"
echo ALLDONE
