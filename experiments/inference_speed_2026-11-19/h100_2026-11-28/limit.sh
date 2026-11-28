# Largest CsPbI3 system on one H100 (2026-11-28). For each size, largest first: export, then kk and aot runs of
# in.limit; stop at the first size where export and both runs succeed. Plus the 10,240 and 3,276,800 references.
. /root/trace-h100/env.sh; K=$R/kit; cd $SRC
cap() { python3 -c "import math,sys; n,g,e=map(int,sys.argv[1:]); print(n, math.ceil(1.1*(n+g)/1024)*1024, math.ceil(1.1*e/4096)*4096)" $1 $2 $3; }
ex() { local n=$1; [ -f $PKG/$n.pt2 ] && { echo "$n exists"; return 0; }; local t0=$(date +%s)
  peakmem $PKG/$n.export $P -m transformers_ace.aot_deploy --checkpoint $IN/model_h100.pt --output $PKG/$n.pt2 --type-map Cs Pb I \
    --max-local $2 --max-atoms $3 --max-edges $4 $F --device cuda > $PKG/$n.export.log 2>&1; local rc=$?
  echo "export $n exit=$rc ok=$(grep -c '\[ok\]' $PKG/$n.export.log) $(tail -1 $PKG/$n.export.mem) $(( $(date +%s) - t0 )) s apps:[$(apps)]"
  [ $rc = 0 ] && [ "$(grep -c '\[ok\]' $PKG/$n.export.log)" = 3 ]; }
run() { local n=$1 rx=$2 ry=$3 st=$4; cd $OUT
  case $st in kk) exe="$LK $KK";; aot) exe=$LC;; esac
  local lg=$OUT/log.limit_${st}_${n}
  peakmem $lg $MPI $exe -in $K/in.limit -var rx $rx -var ry $ry -var ps transformers_ace/aot -var model $PKG/$n.pt2 -log $lg > $lg.out 2>&1; local rc=$?
  echo "run $n $st exit=$rc loop=$(grep '^Loop time' $lg | tail -1 | awk '{print $4}') $(tail -1 $lg.mem) apps:[$(apps)] $(nvidia-smi --query-gpu=clocks.sm,temperature.gpu --format=csv,noheader)"
  cd $SRC; return $rc; }
echo "start $(date -u +%FT%T) apps:[$(apps)]"
run cs10k 1 1 kk; run cs10k 1 1 aot; run cs3277k 20 16 kk
for spec in "cs6554k 20 32 6553600 1396743 124998400" "cs5734k 20 28 5734400 1227939 109373600" "cs4915k 20 24 4915200 1059135 93748800"; do
  set -- $spec; n=$1
  if ex $n $(cap $4 $5 $6) && run $n $2 $3 kk && run $n $2 $3 aot; then echo "LARGEST_OK $n"; break; fi
done
echo "LIMIT_DONE $(date -u +%FT%T)"
