# F5 follow-up: run-to-run spread of the 10 ps water NVE drift, old vs fixed Kokkos binary (w1_water, 0.5 fs).
set -u
O=/home/bp443/pa483/tmp/fixspeed; W=/home/bp443/pa483/water_bench; LT=/home/bp443/pa483/lammps-trace
KK="-k on g 1 -sf kk -pk kokkos newton on neigh half"; export OMP_NUM_THREADS=2
sed 's/velocity        all create 300.0 1428/velocity        all create 300.0 ${seed}/' $W/in.water.nve > $O/in.water.nve.seed
grep -c 'seed}' $O/in.water.nve.seed
cd $W
for seed in 1428 2718; do for bin in old new; do
  exe=$LT/build-kk-aot/lmp; [ $bin = old ] && exe=$exe.pre-20261124
  lg=$O/log.nve_${bin}_s${seed}
  $exe $KK -in $O/in.water.nve.seed -var seed $seed -var dt 0.0005 -var n 20000 -var th 200 -var ps transformers_ace/aot -var model $W/w1_water.pt2 -log $lg > $lg.out 2>&1
  echo "$bin seed $seed exit=$? $(grep '^Loop time' $lg | cut -c1-40) dangerous0=$(grep -c 'Dangerous builds = 0' $lg) apps:[$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)]"
done; done
echo ALLDONE
