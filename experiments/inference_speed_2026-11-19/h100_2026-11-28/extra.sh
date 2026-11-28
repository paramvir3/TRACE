# Pre-registered rule: a cell (system, style) whose spread (max - min) over rounds 1-5 exceeds 3% of its median gets
# rounds 6-10, interleaved over the selected cells only. Arg: "system:style ..." (chosen by collect.py's spread column).
. /root/trace-h100/env.sh; K=$R/kit; cd $OUT
echo "start $(date -u +%FT%T) cells: $1 apps:[$(apps)]"
for rep in 6 7 8 9 10; do for cell in $1; do
  s=${cell%%:*}; st=${cell##*:}
  case $s in
    cs10k) a="-in $K/in.scale -var rx 1 -var ry 1";;   cs20k) a="-in $K/in.scale -var rx 2 -var ry 1";;
    cs41k) a="-in $K/in.scale -var rx 2 -var ry 2";;   cs102k) a="-in $K/in.scale -var rx 5 -var ry 2";;
    cs205k) a="-in $K/in.scale -var rx 5 -var ry 4";;  cs410k) a="-in $K/in.scale -var rx 10 -var ry 4";;
    cs819k) a="-in $K/in.scale -var rx 10 -var ry 8";; cs1638k) a="-in $K/in.scale -var rx 20 -var ry 8";;
    cs3277k) a="-in $K/in.scale -var rx 20 -var ry 16";;
    water) a="-in $K/in.water -var wr 3";;             water54k) a="-in $K/in.water -var wr 5";;
  esac
  case $st in
    kk)  cmd="$LK $KK $a -var ps transformers_ace/aot -var model $PKG/$s.pt2";;
    aot) cmd="$LC $a -var ps transformers_ace/aot -var model $PKG/$s.pt2";;
    ts)  cmd="$LC $a -var ps transformers_ace -var model $PKG/model.transformers_ace.pt";;
  esac
  lg=$OUT/log.${st}_${s}_r$rep
  peakmem $lg $MPI $cmd -log $lg > $lg.out 2>&1; rc=$?
  echo "rep$rep $s $st exit=$rc loop=$(grep '^Loop time' $lg | tail -1 | awk '{print $4}') $(tail -1 $lg.mem) apps:[$(apps)] load:$(cut -d" " -f1 /proc/loadavg) $(nvidia-smi --query-gpu=clocks.sm,temperature.gpu,power.draw --format=csv,noheader)"
done; done
echo "EXTRA_DONE $(date -u +%FT%T)"
