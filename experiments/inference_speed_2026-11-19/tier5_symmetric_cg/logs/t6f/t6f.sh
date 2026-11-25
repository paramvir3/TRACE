# Fused Kokkos cutoff filter (2026-11-24): build, then G1 (step-0 forces old vs new binary), G2 (end-to-end vs the
# float64 training model, s52 packages), G3 (interleaved MD timing, Kokkos, s52 packages).
set -u
B=/home/bp443/pa483/lammps-trace; O=/home/bp443/pa483/tmp/t6f; mkdir -p $O
(cd $B/build-kk-aot && nice make -j4 lmp > $O/build.log 2>&1); echo "build exit $? $(tail -1 $O/build.log)"
KK="-k on g 1 -sf kk -pk kokkos newton on neigh half"; export OMP_NUM_THREADS=2
NEW=$B/build-kk-aot/lmp; OLD=$B/build-kk-aot/lmp.fix2-20261124; T=/home/bp443/pa483/tmp/t52; W=/home/bp443/pa483/water_bench
apps() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' '; }
until [ -z "$(apps)" ]; do sleep 300; done
echo "== G1 $(date -u +%T)"
cd /home/bp443/pa483/tmp/e2e
for case in "e2e_water/frame393_768at.data:H O:$T/s52_water.pt2" "e2e_cs_CPIrattled/data.data:Cs Pb I:$T/s52_10k.pt2"; do
  IFS=: read f types pk <<< "$case"; n=$(basename $(dirname $f))
  for bin in old new; do exe=$NEW; [ $bin = old ] && exe=$OLD
    $exe $KK -in in.e2e -var data $f -var ps transformers_ace/aot -var model $pk -var types "$types" -var out $O/f.g1_${bin}_$n -log $O/log.g1_${bin}_$n > /dev/null 2>&1 || echo "FAIL g1 $bin $n"
  done
done
echo "== G2 $(date -u +%T)"
for D in e2e_trans e2e_water e2e_cs_CPI e2e_cs_CPIrattled; do
  case $D in e2e_trans|e2e_water) types="H O"; pk=$T/s52_water.pt2;; *) types="Cs Pb I"; pk=$T/s52_10k.pt2;; esac
  for f in $D/frame*.data $D/data.data; do [ -f "$f" ] || continue; name=$(basename $f .data)
    $NEW $KK -in in.e2e -var data $f -var ps transformers_ace/aot -var model $pk -var types "$types" -var out $D/f.kk_s52_g2.$name -log $D/log.kk_s52_g2.$name > /dev/null 2>&1 || echo "FAIL g2 $D $name"
  done
done
echo "== G3 $(date -u +%T)"
cd /home/bp443/pa483/symmetrix-h2h/run
for rep in 1 2 3; do for sys in cs10k cs20k water; do
  case $sys in cs10k) a="-in in.cspbi3 -var rx 1"; s=10k;; cs20k) a="-in in.cspbi3 -var rx 2"; s=20k;; water) a="-in $W/in.water.t"; s=water;; esac
  for bin in old new; do exe=$NEW; [ $bin = old ] && exe=$OLD
    lg=$O/log.t_${bin}_${sys}_r$rep
    $exe $KK $a -var ps transformers_ace/aot -var model $T/s52_$s.pt2 -log $lg > $lg.out 2>&1 || echo "FAIL $bin $sys"
    echo "rep$rep $sys kk $bin $(grep '^Loop time' $lg | tail -1 | awk '{print $4}') apps:[$(apps)]"
  done
done; done
echo ALLDONE
