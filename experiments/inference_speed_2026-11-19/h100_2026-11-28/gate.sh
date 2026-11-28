# Correctness gate on the H100, before any timing counts (pre-registered in README.md):
#  G2  tests/test_lammps_pair_regressions.py (8 tests)
#  G3  LAMMPS run 0 against the float64 training model (tools/speed/lammps_end_to_end.py; the 10 reference structures (14 files with cases.json) are
#      the committed ones of tier5_symmetric_cg/logs/e2e_mg), both pair styles, 1 GPU, newton on
. /root/trace-h100/env.sh; K=$R/kit
echo "start $(date -u +%FT%T) apps:[$(apps)]"
cd $SRC
export TRACE_LMP_KK=$LK TRACE_LMP_CPU=$LC TRACE_PKG_CS=$PKG/r50_cs.pt2 TRACE_PKG_WAT=$PKG/r50_wat.pt2
export TRACE_MPIRUN="mpirun --allow-run-as-root --timeout 300 --bind-to none"
$P -m pytest -q -p no:cacheprovider -rA --basetemp=$OUT/lmp_regress tests/test_lammps_pair_regressions.py > $OUT/gate_regress.log 2>&1
echo "G2 exit=$? $(grep -E '[0-9]+ (passed|failed)' $OUT/gate_regress.log | tail -1)"
E=$R/e2e; cd $E
for sys in cs_CPI cs_CPIrattled water trans; do
  case $sys in water|trans) D=e2e_$sys; types="H O"; pk=$PKG/water.pt2;; *) D=e2e_$sys; types="Cs Pb I"; pk=$PKG/cs10k.pt2;; esac
  for f in $D/*.data; do name=$(basename $f .data)
    case $name in f.*|log.*|out.*) continue;; esac   # pc38's dumps also end in .data (first H100 run lacked this skip)
    for tag in h100_kk h100_aot; do
      case $tag in *kk) exe="$LK $KK";; *) exe=$LC;; esac
      $MPI $exe -in $K/in.e2e -var nw on -var data $f -var ps transformers_ace/aot -var model $pk -var types "$types" \
        -var out $D/f.$tag.$name -log $D/log.$tag.$name > $D/out.$tag.$name 2>&1 || echo "FAIL $sys $name $tag"
    done
  done
done
cd $SRC; for sys in cs_CPI cs_CPIrattled water trans; do echo "######## e2e_$sys"; $P tools/speed/lammps_end_to_end.py score $E/e2e_$sys h100_kk h100_aot; done > $OUT/gate_e2e.log 2>&1
echo "G3 PASS lines: $(grep -c PASS $OUT/gate_e2e.log), FAIL lines: $(grep -c FAIL $OUT/gate_e2e.log)"
echo "GATE_DONE $(date -u +%FT%T) apps:[$(apps)]"
