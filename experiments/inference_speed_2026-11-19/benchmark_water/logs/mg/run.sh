set -u
M=/home/bp443/pa483/water_bench/mg; cd $M; rm -f where.C
K=/home/bp443/pa483/lammps-trace/build-kk-aot/lmp; PK=/home/bp443/pa483/water_bench/w1_water.pt2
MPI="mpirun --mca btl tcp,self --mca btl_tcp_if_include 10.185.91.0/24 --mca oob_tcp_if_include 10.185.91.0/24 -x PATH --bind-to none"
KK="-k on g 1 -sf kk -pk kokkos newton on neigh half"
for c in A B C; do
  case $c in A) H="-np 1 --host phy-tcm-pc38:1";; B) H="-np 2 --host phy-tcm-pc38:2";; C) H="-np 2 --host phy-tcm-pc10:1,phy-tcm-pc38:1";; esac
  $MPI $H $M/wrap.sh $K $KK -in /home/bp443/pa483/water_bench/in.water.f -var ps transformers_ace/aot -var model $PK -var out $M/f_$c.txt -log $M/log.$c > $M/out.$c 2>&1
  echo "$(date -u +%H:%M) $c exit=$? $(grep -m1 "MPI tasks" $M/log.$c) | $(grep -A1 "Step  *PotEng" $M/log.$c | tail -1)"
done
echo ALLDONE
