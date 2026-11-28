# F4: speed of the fixed binaries against the previous ones (lmp.pre-20261124), interleaved, 3 repeats; then F5: water
# NVE 10 ps at 0.5 fs with the fixed Kokkos binary and w1_water (the water benchmark's protocol).
set -u
O=/home/bp443/pa483/tmp/fixspeed; mkdir -p $O; cd /home/bp443/pa483/symmetrix-h2h/run
LT=/home/bp443/pa483/lammps-trace; KK="-k on g 1 -sf kk -pk kokkos newton on neigh half"; export OMP_NUM_THREADS=2
T=/home/bp443/pa483/tmp/t5; W=/home/bp443/pa483/water_bench
apps() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' '; }
for rep in 1 2 3; do for sys in cs10k cs20k water; do
  case $sys in cs10k) a="-in in.cspbi3 -var rx 1"; pk=$T/s51_10k.pt2;; cs20k) a="-in in.cspbi3 -var rx 2"; pk=$T/s51_20k.pt2;; water) a="-in $W/in.water.t"; pk=$T/s51_water.pt2;; esac
  for style in kk cpu; do for bin in old new; do
    case $style in kk) exe=$LT/build-kk-aot/lmp; flags=$KK;; cpu) exe=$LT/build-aot/lmp; flags="";; esac
    [ $bin = old ] && exe=$exe.pre-20261124
    lg=$O/log.${style}_${bin}_${sys}_r$rep
    $exe $flags $a -var ps transformers_ace/aot -var model $pk -log $lg > $lg.out 2>&1 || echo "FAIL $style $bin $sys"
    echo "rep$rep $sys $style $bin $(grep '^Loop time' $lg | tail -1 | awk '{print $4}') apps:[$(apps)] load:$(cut -d' ' -f1 /proc/loadavg)"
  done; done
done; done
cd $W
lg=$O/log.nve_kk_fix_0.0005
$LT/build-kk-aot/lmp $KK -in in.water.nve -var dt 0.0005 -var n 20000 -var th 200 -var ps transformers_ace/aot -var model $W/w1_water.pt2 -log $lg > $lg.out 2>&1
echo "nve exit=$? $(grep '^Loop time' $lg | cut -c1-60) dangerous0=$(grep -c 'Dangerous builds = 0' $lg) apps:[$(apps)]"
echo ALLDONE
