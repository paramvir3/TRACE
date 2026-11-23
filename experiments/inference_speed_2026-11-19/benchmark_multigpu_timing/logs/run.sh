set -u
D=/home/bp443/pa483/tmp/mgt; mkdir -p $D; cd /home/bp443/pa483/symmetrix-h2h/run
K=/home/bp443/pa483/lammps-trace/build-kk-aot/lmp; B=/home/bp443/pa483/trace-speed/lammps_bench/pkg
W=/home/bp443/pa483/water_bench
MPI="mpirun --mca btl tcp,self --mca btl_tcp_if_include 10.185.91.0/24 --mca oob_tcp_if_include 10.185.91.0/24 -x OMP_NUM_THREADS=2 -x PATH -x LD_LIBRARY_PATH --bind-to none"
KK="-k on g 1 -sf kk -pk kokkos newton on neigh half"
export OMP_NUM_THREADS=2
for rep in 1 2 3; do for sys in cs10k cs20k water; do
  case $sys in cs10k) a="-in in.cspbi3 -var rx 1"; pk=$B/d416_10k.pt2;; cs20k) a="-in in.cspbi3 -var rx 2"; pk=$B/d416_20k.pt2;; water) a="-in $W/in.water.t"; pk=$W/w1_water.pt2;; esac
  for c in A P B C; do
    case $c in A) H="-np 1 --host phy-tcm-pc38:1";; P) H="-np 1 --host phy-tcm-pc10:1";; B) H="-np 2 --host phy-tcm-pc38:2";; C) H="-np 2 --host phy-tcm-pc10:1,phy-tcm-pc38:1";; esac
    t=${c}_${sys}_r$rep; lg=$D/log.$t
    nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -lms 500 > $D/util10.$t & sp=$!
    a10="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')"
    a38="$(ssh -o BatchMode=yes phy-tcm-pc38 nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')"
    $MPI $H $D/wrap.sh $K $KK $a -var ps transformers_ace/aot -var model $pk -log $lg > $D/out.$t 2>&1; ex=$?
    kill $sp
    echo "$(date -u +%H:%M:%S) $t exit=$ex loop=$(grep '^Loop time' $lg | tail -1 | awk '{print $4}') $(grep -m1 'MPI tasks' $lg | awk '{print $5"x"$9}') pc10apps:[$a10] pc38apps:[$a38] util10mean=$(awk '{s+=$1;n++} END{printf "%.0f", n?s/n:-1}' $D/util10.$t)"
  done
done; done
echo ALLDONE
