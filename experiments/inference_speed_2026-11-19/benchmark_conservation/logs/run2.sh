set -u
D=/home/bp443/pa483/tmp/nve; H=$HOME/pa483/symmetrix-h2h; M=$H/models; SL=$H/lammps-sym/build-kk/lmp
K=$HOME/pa483/lammps-trace/build-kk-aot/lmp; L=$HOME/pa483/lammps-trace/build-aot/lmp; B=$HOME/pa483/trace-speed/lammps_bench/pkg
KK="-k on g 1 -sf kk -pk kokkos newton on neigh half"; export OMP_NUM_THREADS=2; cd $D
run() { # code sys dt n th
  local code=$1 sys=$2 dt=$3 n=$4 th=$5 lg=$D/log.$1_$2_$3
  case $sys in cs) mm=mace-mp-0b3-medium-53-55-82.json; p=d416_10k;; water) mm=mace-mp-0b3-medium-1-8.json; p=d416_water;; esac
  local v="-in $D/in.$sys -var dt $dt -var n $n -var th $th -log $lg"
  case $code in
    trace_kk)  $K $KK $v -var ps transformers_ace/aot -var model $B/$p.pt2 > $lg.out 2>&1;;
    trace_cpu) $L $v -var ps transformers_ace/aot -var model $B/$p.pt2 > $lg.out 2>&1;;
    sym32)     $SL $KK $v -var ps symmetrix/mace/foundation/float32 -var model $M/$mm > $lg.out 2>&1;;
    symmix)    $SL $KK $v -var ps symmetrix/mace/foundation/float32-mixed -var model $M/$mm > $lg.out 2>&1;;
  esac
  echo "$(date +%H:%M) $code $sys dt=$dt exit=$? $(grep "^Loop time" $lg | cut -c1-40) $(grep -c "Dangerous builds = 0" $lg.out)"
}
# Amendment 2026-11-21 09:35: water dropped (the TRACE checkpoint is CsPbI3-only); remaining CsPbI3 runs on the free pc38.
run trace_cpu cs 0.002 25000 50
for c in sym32 symmix; do run $c cs 0.002 25000 50; run $c cs 0.001 50000 100; done
echo ALLDONE
