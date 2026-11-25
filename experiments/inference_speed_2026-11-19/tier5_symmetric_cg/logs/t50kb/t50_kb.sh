# (1) Kokkos communication options and (4) load balance, TRACE 2-GPU at 50k atoms, Open MPI M2 transport (2026-11-25).
set -u
ulimit -n 65536
O=/home/bp443/pa483/tmp/t50; KB=$O/kb; mkdir -p $KB; cd /home/bp443/pa483/symmetrix-h2h/run
sed 's/^replicate       5 5 5$/replicate       5 5 5\nbalance         1.0 x ${cut}/' $O/in.water50k.t > $KB/in.water50k.bal.t
sed 's/^replicate       ${rx} 1 1$/replicate       ${rx} 1 1\nbalance         1.0 x ${cut}/' in.cspbi3 > $KB/in.cspbi3.bal
grep -c "^balance" $KB/in.water50k.bal.t $KB/in.cspbi3.bal
K=/home/bp443/pa483/lammps-trace/build-kk-aot/lmp
MPI="mpirun --mca btl tcp,self --mca btl_tcp_if_include 10.185.91.0/24 --mca oob_tcp_if_include 10.185.91.0/24 -x OMP_NUM_THREADS=2 -x PATH -x LD_LIBRARY_PATH --bind-to none --mca btl_tcp_sndbuf 4194304 --mca btl_tcp_rcvbuf 4194304 --mca btl_tcp_eager_limit 524288 --mca btl_tcp_rndv_eager_limit 524288 --mca btl_tcp_max_send_size 524288 -np 2 --host phy-tcm-pc10:1,phy-tcm-pc38:1"
apps() { echo "pc10[$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')] pc38[$(ssh -o BatchMode=yes phy-tcm-pc38 nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')]"; }
for rep in 1 2 3; do for s in cs wat; do
  for cfg in K0 K1 B1 B2; do
    case $s in cs) base="-in $KB/in.cspbi3.bal -var rx 5"; c1=0.503; c2=0.510;; wat) base="-in $KB/in.water50k.bal.t"; c1=0.5016; c2=0.505;; esac
    PK="-k on g 1 -sf kk -pk kokkos newton on neigh half"; cut=0.5
    case $cfg in K1) PK="$PK comm host";; B1) cut=$c1;; B2) cut=$c2;; esac
    lg=$KB/log.${cfg}_${s}_r$rep
    $MPI $K $PK $base -var cut $cut -var ps transformers_ace/aot -var model $O/r50_$s.pt2 -log $lg > $lg.out 2>&1
    echo "rep$rep $s $cfg cut=$cut exit=$? loop=$(grep '^Loop time' $lg | tail -1 | awk '{print $4}') comm=$(grep -A6 'MPI task timing breakdown' $lg | grep '^Comm' | tail -1 | awk '{print $5"/"$7}') pair=$(grep -A6 'MPI task timing breakdown' $lg | grep '^Pair' | tail -1 | awk '{print $5"/"$7}') nlocal=$(grep '^Nlocal' $lg | tail -1 | awk '{print $2"/"$4"/"$6}') $(apps)"
  done
done; done
echo ALLDONE
