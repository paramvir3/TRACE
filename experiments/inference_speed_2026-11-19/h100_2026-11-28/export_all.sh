# Export every package on the H100 from the committed code (64672f8). Capacities: the README packages' for 10k, 20k and
# water 11,664 (same as pc38); otherwise capacities.py's exact step-0 counts + 10% (atoms rounded up to 1024, edges to 4096).
. /root/trace-h100/env.sh; cd $SRC
CK=$IN/model_h100.pt; CW=$IN/water_ccsd_june_projected.pt
ex() { # name ckpt types max_local max_atoms max_edges
  local n=$1; [ -f $PKG/$n.pt2 ] && { echo "$n exists"; return; }
  local t0=$(date +%s)
  peakmem $PKG/$n.export $P -m transformers_ace.aot_deploy --checkpoint $2 --output $PKG/$n.pt2 --type-map $3 \
    --max-local $4 --max-atoms $5 --max-edges $6 $F --device cuda > $PKG/$n.export.log 2>&1
  echo "$n exit=$? ok=$(grep -c '\[ok\]' $PKG/$n.export.log) $(tail -1 $PKG/$n.export.mem) $(( $(date +%s) - t0 )) s apps:[$(apps)]"
}
cap() { python3 -c "import math,sys; n,g,e=map(int,sys.argv[1:]); print(n, math.ceil(1.1*(n+g)/1024)*1024, math.ceil(1.1*e/4096)*4096)" $1 $2 $3; }
echo "start $(date -u +%FT%T) apps:[$(apps)]"
# TorchScript model for the old table's second column
[ -f $PKG/model.transformers_ace.pt ] || $P -m transformers_ace.deploy --checkpoint $CK --output $PKG/model.transformers_ace.pt --type-map Cs Pb I > $PKG/ts.export.log 2>&1; echo "ts exit=$?"
ex cs10k  $CK "Cs Pb I" 10240 18432 217088
ex cs20k  $CK "Cs Pb I" 20480 32768 425984
ex water  $CW "H O" 11664 28672 1114112
ex cs41k  $CK "Cs Pb I" $(cap 40960 17133 781240)
ex cs102k $CK "Cs Pb I" $(cap 102400 36063 1953100)
ex water54k $CW "H O" $(cap 54000 33309 5012750)
# for tests/test_lammps_pair_regressions.py: the same capacities as pc38's t50/r50_* packages
ex r50_cs  $CK "Cs Pb I" 27648 39936 532480
ex r50_wat $CW "H O" 28672 65536 2738176
ex cs205k $CK "Cs Pb I" $(cap 204800 60255 3906200)
ex cs410k $CK "Cs Pb I" $(cap 409600 111875 7812400)
ex cs819k $CK "Cs Pb I" $(cap 819200 200399 15624800)
# added 2026-11-28 10:47 after 819,200 exported at 10 GB peak (pre-registered: sizes grow until export or run fails)
ex cs1638k $CK "Cs Pb I" $(cap 1638400 383919 31249600)
ex cs3277k $CK "Cs Pb I" $(cap 3276800 721527 62499200)
echo "EXPORT_DONE $(date -u +%FT%T)"
