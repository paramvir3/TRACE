# (1) Kokkos comm device (default) vs comm host, without the balance command (2026-11-25).
set -u
ulimit -n 65536
O=/home/bp443/pa483/tmp/t50; KB=$O/kb; cd /home/bp443/pa483/symmetrix-h2h/run
K=/home/bp443/pa483/lammps-trace/build-kk-aot/lmp
MPI="mpirun --mca btl tcp,self --mca btl_tcp_if_include 10.185.91.0/24 --mca oob_tcp_if_include 10.185.91.0/24 -x OMP_NUM_THREADS=2 -x PATH -x LD_LIBRARY_PATH --bind-to none --mca btl_tcp_sndbuf 4194304 --mca btl_tcp_rcvbuf 4194304 --mca btl_tcp_eager_limit 524288 --mca btl_tcp_rndv_eager_limit 524288 --mca btl_tcp_max_send_size 524288 -np 2 --host phy-tcm-pc10:1,phy-tcm-pc38:1"
apps() { echo "pc10[$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')] pc38[$(ssh -o BatchMode=yes phy-tcm-pc38 nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')]"; }
for rep in 1 2 3; do for s in cs wat; do for cfg in K0 K1; do
  case $s in cs) base="-in in.cspbi3 -var rx 5";; wat) base="-in $O/in.water50k.t";; esac
  PK="-k on g 1 -sf kk -pk kokkos newton on neigh half"; [ $cfg = K1 ] && PK="$PK comm host"
  lg=$KB/log.N${cfg}_${s}_r$rep
  $MPI $K $PK $base -var ps transformers_ace/aot -var model $O/r50_$s.pt2 -log $lg > $lg.out 2>&1
  echo "rep$rep $s $cfg exit=$? loop=$(grep '^Loop time' $lg | tail -1 | awk '{print $4}') comm=$(grep -A6 'MPI task timing breakdown' $lg | grep '^Comm' | tail -1 | awk '{print $5}') neigh=$(grep -A6 'MPI task timing breakdown' $lg | grep '^Neigh' | tail -1 | awk '{print $5}') pair=$(grep -A6 'MPI task timing breakdown' $lg | grep '^Pair' | tail -1 | awk '{print $5}') $(apps)"
done; done; done
echo ALLDONE
