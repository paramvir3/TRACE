# REPS selects the rounds; TS_LARGE="" drops TorchScript above 102,400 atoms (out of memory in rounds 1-2, 2026-11-28).
# Timing on the H100: median (and min-max) of 5 interleaved repeats (pc38 used 3) of 100 MD steps (Loop time of the second run), mpirun -np 1,
# OMP_NUM_THREADS=2 (pc38's protocol). Styles: kk = transformers_ace/aot/kk, aot = transformers_ace/aot (CPU-side
# style), ts = transformers_ace (TorchScript; CsPbI3 only, as in the README's H100 table). Arg 1: the systems to run.
. /root/trace-h100/env.sh; K=$R/kit; cd $OUT
SYS=${1:-"cs10k cs20k cs41k cs102k water water54k"}
echo "start $(date -u +%FT%T) apps:[$(apps)] $(nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader)"
# environment record, once per bench run
nvidia-smi -q > $OUT/env_nvidia-smi-q.txt 2>&1; $P -m pip freeze > $OUT/env_pip_freeze.txt 2>&1
$LK -h > $OUT/env_lmp_kk_h.txt 2>&1; $LC -h > $OUT/env_lmp_cpu_h.txt 2>&1; lscpu > $OUT/env_lscpu.txt; free -g > $OUT/env_free.txt
for f in $PKG/*.pt2.metadata.txt; do echo "== $f"; cat $f; done > $OUT/env_package_metadata.txt
for rep in ${REPS:-1 2 3 4 5}; do for s in $SYS; do
  case $s in
    cs10k) a="-in $K/in.scale -var rx 1 -var ry 1";;   cs20k) a="-in $K/in.scale -var rx 2 -var ry 1";;
    cs41k) a="-in $K/in.scale -var rx 2 -var ry 2";;   cs102k) a="-in $K/in.scale -var rx 5 -var ry 2";;
    cs205k) a="-in $K/in.scale -var rx 5 -var ry 4";;  cs410k) a="-in $K/in.scale -var rx 10 -var ry 4";;
    cs819k) a="-in $K/in.scale -var rx 10 -var ry 8";;   cs1638k) a="-in $K/in.scale -var rx 20 -var ry 8";;
    cs3277k) a="-in $K/in.scale -var rx 20 -var ry 16";;
    water) a="-in $K/in.water -var wr 3";;            water54k) a="-in $K/in.water -var wr 5";;
  esac
  case $s in water*) styles="kk aot";; cs10k|cs20k|cs41k|cs102k) styles="kk aot ts";; *) styles="kk aot ${TS_LARGE-ts}";; esac
  for st in $styles; do
    [ -f $PKG/$s.pt2 ] || { echo "rep$rep $s $st NO_PACKAGE"; continue; }
    case $st in
      kk)  cmd="$LK $KK $a -var ps transformers_ace/aot -var model $PKG/$s.pt2";;
      aot) cmd="$LC $a -var ps transformers_ace/aot -var model $PKG/$s.pt2";;
      ts)  cmd="$LC $a -var ps transformers_ace -var model $PKG/model.transformers_ace.pt";;
    esac
    lg=$OUT/log.${st}_${s}_r$rep
    peakmem $lg $MPI $cmd -log $lg > $lg.out 2>&1; rc=$?
    echo "rep$rep $s $st exit=$rc loop=$(grep '^Loop time' $lg | tail -1 | awk '{print $4}') $(tail -1 $lg.mem) apps:[$(apps)] load:$(cut -d" " -f1 /proc/loadavg) $(nvidia-smi --query-gpu=clocks.sm,temperature.gpu,power.draw --format=csv,noheader)"
  done
done; done
echo "BENCH_DONE $(date -u +%FT%T)"
