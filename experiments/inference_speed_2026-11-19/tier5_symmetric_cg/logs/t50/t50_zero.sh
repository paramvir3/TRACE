set -u
ulimit -n 65536
O=/home/bp443/pa483/tmp/t50; cd $O
K=/home/bp443/pa483/lammps-trace/build-kk-aot/lmp
MPI="mpirun --mca btl tcp,self --mca btl_tcp_if_include 10.185.91.0/24 --mca oob_tcp_if_include 10.185.91.0/24 -x OMP_NUM_THREADS=2 -x PATH -x LD_LIBRARY_PATH --bind-to none"
KK="-k on g 1 -sf kk -pk kokkos newton on neigh half"
apps() { echo "pc10[$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')] pc38[$(ssh -o BatchMode=yes phy-tcm-pc38 nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')]"; }
for rep in 1 2 3; do
  for s in cs wat; do
    case $s in cs) v="-var data /home/bp443/pa483/symmetrix-h2h/data.NVT -var rx 5 -var ry 1 -var rz 1";; wat) v="-var data /home/bp443/pa483/symmetrix-h2h/water.lammps-data -var rx 5 -var ry 5 -var rz 5";; esac
    for c in A C; do
      case $c in A) H="-np 1 --host phy-tcm-pc38:1";; C) H="-np 2 --host phy-tcm-pc10:1,phy-tcm-pc38:1";; esac
      lg=$O/log.Z_${c}_${s}_r$rep
      $MPI $H $K $KK -in $O/in.zero $v -log $lg > $lg.out 2>&1
      echo "rep$rep $s $c exit=$? loop=$(grep '^Loop time' $lg | tail -1 | awk '{print $4}') $(apps)"
    done
  done
done
echo ALLDONE
