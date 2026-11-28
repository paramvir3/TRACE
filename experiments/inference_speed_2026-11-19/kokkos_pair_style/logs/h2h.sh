cd /home/bp443/pa483/symmetrix-h2h/run; D=/home/bp443/pa483/tmp/kkf
H=$HOME/pa483/symmetrix-h2h; M=$H/models; SL=$H/lammps-sym/build-kk/lmp; KK="-k on g 1 -sf kk -pk kokkos newton on neigh half"
K=$HOME/pa483/lammps-trace/build-kk-aot/lmp; L=$HOME/pa483/lammps-trace/build-aot/lmp; B=$HOME/pa483/trace-speed/lammps_bench/pkg; export OMP_NUM_THREADS=2
for rep in 1 2 3; do for sys in cs10k cs20k water; do
  case $sys in cs10k) a="-in in.cspbi3 -var rx 1"; s=10k; mm=mace-mp-0b3-medium-53-55-82.json;; cs20k) a="-in in.cspbi3 -var rx 2"; s=20k; mm=mace-mp-0b3-medium-53-55-82.json;; water) a="-in in.water"; s=water; mm=mace-mp-0b3-medium-1-8.json;; esac
  for code in trace_cpu trace_kk sym_float32 sym_float32-mixed; do
    lg=$D/log.h_${code}_$sys
    case $code in
      trace_cpu) $L $a -var ps transformers_ace/aot -var model $B/d415_$s.pt2 -log $lg > $lg.out 2>&1 || echo FAILED $code $sys;;
      trace_kk) $K $KK $a -var ps transformers_ace/aot -var model $B/d415_$s.pt2 -log $lg > $lg.out 2>&1 || echo FAILED $code $sys;;
      *) $SL $KK $a -var ps symmetrix/mace/foundation/${code#sym_} -var model $M/$mm -log $lg > $lg.out 2>&1 || echo FAILED $code $sys;;
    esac
    echo "rep$rep $sys $code $(grep "^Loop time" $lg | tail -1 | awk "{print \$4}") apps:[$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr "\n" " ")] load:$(cut -d" " -f1 /proc/loadavg)"
  done
done; done
echo ALLDONE
