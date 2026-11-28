# 2-GPU energy conservation at 50k atoms (2026-11-25): NVE, 1 GPU (pc38, whole-system package) against pc10 + pc38
# (per-rank packages, Open MPI M2 transport). Same input, seed and start (velocity create, loop all).
set -u
ulimit -n 65536
O=/home/bp443/pa483/tmp/t50; N=$O/nve; mkdir -p $N; cd $N
sed 's#^read_data       /home/bp443/pa483/symmetrix-h2h/data.NVT#read_data       /home/bp443/pa483/symmetrix-h2h/data.NVT\nreplicate       5 1 1#' /home/bp443/pa483/tmp/nve/in.cs > in.cs50k
sed 's/replicate       3 3 3/replicate       5 5 5/' /home/bp443/pa483/water_bench/in.water.nve > in.water50k
grep -c "replicate       5" in.cs50k in.water50k
K=/home/bp443/pa483/lammps-trace/build-kk-aot/lmp
MPI="mpirun --mca btl tcp,self --mca btl_tcp_if_include 10.185.91.0/24 --mca oob_tcp_if_include 10.185.91.0/24 -x OMP_NUM_THREADS=2 -x PATH -x LD_LIBRARY_PATH --bind-to none --mca btl_tcp_sndbuf 4194304 --mca btl_tcp_rcvbuf 4194304 --mca btl_tcp_eager_limit 524288 --mca btl_tcp_rndv_eager_limit 524288 --mca btl_tcp_max_send_size 524288"
KK="-k on g 1 -sf kk -pk kokkos newton on neigh half"
apps() { echo "pc10[$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')] pc38[$(ssh -o BatchMode=yes phy-tcm-pc38 nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')]"; }
for s in cs wat; do
  case $s in cs) inp="-in in.cs50k -var dt 0.002 -var n 5000 -var th 10";; wat) inp="-in in.water50k -var dt 0.0005 -var n 20000 -var th 20";; esac
  for c in A C; do
    case $c in A) H="-np 1 --host phy-tcm-pc38:1"; pk=$O/w50_$s.pt2;; C) H="-np 2 --host phy-tcm-pc10:1,phy-tcm-pc38:1"; pk=$O/r50_$s.pt2;; esac
    echo "$(date -u +%T) start $s $c $(apps)"
    lg=$N/log.nve_${c}_$s
    $MPI $H $K $KK $inp -var ps transformers_ace/aot -var model $pk -log $lg > $lg.out 2>&1
    echo "$(date -u +%T) $s $c exit=$? $(grep '^Loop time' $lg | cut -c1-60) dangerous0=$(grep -c 'Dangerous builds = 0' $lg) lost=$(grep -ci 'lost atoms' $lg) $(apps)"
  done
done
echo ALLDONE
