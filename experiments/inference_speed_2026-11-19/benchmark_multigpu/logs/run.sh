set -u
D=/home/bp443/pa483/tmp/mg; cd $D
K=/home/bp443/pa483/lammps-trace/build-kk-aot/lmp; B=/home/bp443/pa483/trace-speed/lammps_bench/pkg
MPI="mpirun --mca btl tcp,self --mca btl_tcp_if_include 10.185.91.0/24 --mca oob_tcp_if_include 10.185.91.0/24 -x OMP_NUM_THREADS=2 -x PATH -x LD_LIBRARY_PATH --bind-to none"
KK="-k on g 1 -sf kk -pk kokkos newton on neigh half"
for s in 10k 20k; do rx=1; [ $s = 20k ] && rx=2
  for c in A B C; do
    case $c in A) H="-np 1 --host phy-tcm-pc38:1";; B) H="-np 2 --host phy-tcm-pc38:2";; C) H="-np 2 --host phy-tcm-pc10:1,phy-tcm-pc38:1";; esac
    $MPI $H $K $KK -in in.f -var rx $rx -var ps transformers_ace/aot -var model $B/d416_$s.pt2 -var out $D/f_${c}_$s.txt -log $D/log.${c}_$s > $D/out.${c}_$s 2>&1
    echo "$(date -u +%H:%M) $s $c exit=$? $(grep -m1 "MPI tasks" $D/log.${c}_$s) | $(grep -A1 "Step  *PotEng" $D/log.${c}_$s | tail -1)"
  done
done
echo ALLDONE
