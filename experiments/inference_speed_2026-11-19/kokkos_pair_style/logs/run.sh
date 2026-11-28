cd /home/bp443/pa483/symmetrix-h2h/run; D=/home/bp443/pa483/tmp/kkf
K=$HOME/pa483/lammps-trace/build-kk-aot/lmp; L=$HOME/pa483/lammps-trace/build-aot/lmp; B=$HOME/pa483/trace-speed/lammps_bench/pkg; export OMP_NUM_THREADS=2
for sys in cs10k water; do
  case $sys in cs10k) a="-in $D/in.cspbi3.f -var rx 1"; m=$B/d415_10k.pt2;; water) a="-in $D/in.water.f"; m=$B/d415_water.pt2;; esac
  $L $a -var ps transformers_ace/aot -var model $m -var out $D/f_cpu_$sys.txt -log $D/log.cpu_$sys > $D/out.cpu_$sys 2>&1 || echo FAILED cpu $sys
  $K -k on g 1 -sf kk -pk kokkos newton on neigh half $a -var ps transformers_ace/aot -var model $m -var out $D/f_kk_$sys.txt -log $D/log.kk_$sys > $D/out.kk_$sys 2>&1 || echo FAILED kk $sys
done
echo FORCES_DONE
for rep in 1 2 3; do for sys in cs10k water; do
  case $sys in cs10k) a="-in in.cspbi3 -var rx 1"; m=$B/d415_10k.pt2;; water) a="-in in.water"; m=$B/d415_water.pt2;; esac
  for v in cpu kk; do
    if [ $v = cpu ]; then $L $a -var ps transformers_ace/aot -var model $m -log $D/log.t_$v > /dev/null 2>&1; else $K -k on g 1 -sf kk -pk kokkos newton on neigh half $a -var ps transformers_ace/aot -var model $m -log $D/log.t_$v > /dev/null 2>&1; fi
    echo "rep$rep $sys $v $(grep "^Loop time" $D/log.t_$v | tail -1 | awk "{print \$4}") apps:[$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr "\n" " ")] load:$(cut -d" " -f1 /proc/loadavg)"
  done
done; done
echo ALLDONE
