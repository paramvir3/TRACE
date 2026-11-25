set -u
ulimit -n 65536
O=/home/bp443/pa483/tmp/t50; cd $O
K=/home/bp443/pa483/lammps-trace/build-kk-aot/lmp
BASE="mpirun --mca btl tcp,self --mca btl_tcp_if_include 10.185.91.0/24 --mca oob_tcp_if_include 10.185.91.0/24 -x OMP_NUM_THREADS=2 -x PATH -x LD_LIBRARY_PATH --bind-to none -np 2 --host phy-tcm-pc10:1,phy-tcm-pc38:1"
KK="-k on g 1 -sf kk -pk kokkos newton on neigh half"
V="-var data /home/bp443/pa483/symmetrix-h2h/water.lammps-data -var rx 5 -var ry 5 -var rz 5"
M1="--mca btl_tcp_sndbuf 4194304 --mca btl_tcp_rcvbuf 4194304"
M2="$M1 --mca btl_tcp_eager_limit 524288 --mca btl_tcp_rndv_eager_limit 524288 --mca btl_tcp_max_send_size 524288"
M3="$M2 --mca btl_tcp_links 2"
for rep in 1 2 3; do for m in 0 1 2 3; do
  case $m in 0) X="";; 1) X="$M1";; 2) X="$M2";; 3) X="$M3";; esac
  lg=$O/log.M${m}_wat_r$rep
  $BASE $X $K $KK -in $O/in.zero $V -log $lg > $lg.out 2>&1
  echo "rep$rep M$m exit=$? comm=$(grep -A6 'MPI task timing breakdown' $lg | grep '^Comm' | tail -1 | awk '{print $5"/"$7}') loop=$(grep '^Loop time' $lg | tail -1 | awk '{print $4}')"
done; done
echo ALLDONE
