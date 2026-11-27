# Speed of the review-fixed binaries (2026-11-27) against lmp.a2578a5, interleaved, 3 repeats, mpirun -np 1 for both.
set -u
ulimit -n 65536
O=/home/bp443/pa483/tmp/speedfix; mkdir -p $O; cd /home/bp443/pa483/symmetrix-h2h/run
LT=/home/bp443/pa483/lammps-trace; KK="-k on g 1 -sf kk -pk kokkos newton on neigh half"; export OMP_NUM_THREADS=2
T=/home/bp443/pa483/tmp/t56; W=/home/bp443/pa483/water_bench
apps() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr "\n" " "; }
for rep in 1 2 3; do for sys in cs10k water; do
  case $sys in cs10k) a="-in in.cspbi3 -var rx 1"; pk=/home/bp443/pa483/tmp/t50/r50_cs.pt2;; water) a="-in $W/in.water.t"; pk=/home/bp443/pa483/tmp/t50/r50_wat.pt2;; esac
  for style in kk cpu; do for bin in old new; do
    case $style in kk) exe=$LT/build-kk-aot/lmp; flags=$KK;; cpu) exe=$LT/build-aot/lmp; flags="";; esac
    [ $bin = old ] && exe=$exe.a2578a5
    lg=$O/log.${style}_${bin}_${sys}_r$rep
    mpirun --timeout 600 --bind-to none -x OMP_NUM_THREADS -np 1 $exe $flags $a -var ps transformers_ace/aot -var model $pk -log $lg > $lg.out 2>&1 || echo "FAIL $style $bin $sys"
    echo "rep$rep $sys $style $bin $(grep "^Loop time" $lg | tail -1 | awk "{print \$4}") apps:[$(apps)] load:$(cut -d" " -f1 /proc/loadavg)"
  done; done
done; done
echo ALLDONE
