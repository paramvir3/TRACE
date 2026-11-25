# TRACE 2-GPU 50k runs with the Open MPI eager setting (M2) against the defaults (M0), interleaved, 3 repeats; plus a
# step-0 force check of M2 for water (2026-11-25).
set -u
ulimit -n 65536
O=/home/bp443/pa483/tmp/t50; cd /home/bp443/pa483/symmetrix-h2h/run
K=/home/bp443/pa483/lammps-trace/build-kk-aot/lmp
BASE="mpirun --mca btl tcp,self --mca btl_tcp_if_include 10.185.91.0/24 --mca oob_tcp_if_include 10.185.91.0/24 -x OMP_NUM_THREADS=2 -x PATH -x LD_LIBRARY_PATH --bind-to none -np 2 --host phy-tcm-pc10:1,phy-tcm-pc38:1"
M2="--mca btl_tcp_sndbuf 4194304 --mca btl_tcp_rcvbuf 4194304 --mca btl_tcp_eager_limit 524288 --mca btl_tcp_rndv_eager_limit 524288 --mca btl_tcp_max_send_size 524288"
KK="-k on g 1 -sf kk -pk kokkos newton on neigh half"
apps() { echo "pc10[$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')] pc38[$(ssh -o BatchMode=yes phy-tcm-pc38 nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')]"; }
$BASE $M2 $K $KK -in $O/in.water50k.f -var ps transformers_ace/aot -var model $O/r50_wat.pt2 -var out $O/f.T1_C_wat_M2 -log $O/log.T1_C_wat_M2 > $O/out.T1_C_wat_M2 2>&1
echo "T1 water M2 exit=$?"
for rep in 1 2 3; do for s in cs wat; do
  case $s in cs) inp="-in in.cspbi3 -var rx 5";; wat) inp="-in $O/in.water50k.t";; esac
  for m in M0 M2; do
    X=""; [ $m = M2 ] && X="$M2"
    lg=$O/log.E_${m}_${s}_r$rep
    $BASE $X $K $KK $inp -var ps transformers_ace/aot -var model $O/r50_$s.pt2 -log $lg > $lg.out 2>&1
    echo "rep$rep $s $m exit=$? loop=$(grep '^Loop time' $lg | tail -1 | awk '{print $4}') comm=$(grep -A6 'MPI task timing breakdown' $lg | grep '^Comm' | tail -1 | awk '{print $5"/"$7}') pair=$(grep -A6 'MPI task timing breakdown' $lg | grep '^Pair' | tail -1 | awk '{print $5"/"$7}') $(apps)"
  done
done; done
echo ALLDONE
