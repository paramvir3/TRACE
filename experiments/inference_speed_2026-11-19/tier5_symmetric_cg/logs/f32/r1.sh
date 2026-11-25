set -u
ulimit -n 65536
O=/home/bp443/pa483/tmp/t50; F=$O/f32; cd /home/bp443/pa483/symmetrix-h2h/run
K=/home/bp443/pa483/lammps-trace/build-kk-aot/lmp
MPI="mpirun --mca btl tcp,self --mca btl_tcp_if_include 10.185.91.0/24 --mca oob_tcp_if_include 10.185.91.0/24 -x OMP_NUM_THREADS=2 -x PATH -x LD_LIBRARY_PATH --bind-to none --mca btl_tcp_sndbuf 4194304 --mca btl_tcp_rcvbuf 4194304 --mca btl_tcp_eager_limit 524288 --mca btl_tcp_rndv_eager_limit 524288 --mca btl_tcp_max_send_size 524288"
OFF="-k on g 1 -sf kk -pk kokkos newton off neigh half"
for s in cs wat; do
  case $s in cs) inp="-in $F/in.f.noff -var rx 5";; wat) inp="-in $F/in.water50k.f.noff";; esac
  for h in B C; do
    case $h in B) H="-np 2 --host phy-tcm-pc38:2";; C) H="-np 2 --host phy-tcm-pc10:1,phy-tcm-pc38:1";; esac
    $MPI $H $K $OFF $inp -var ps transformers_ace/aot -var model $O/r50_$s.pt2 -var out $F/f.R1b_${h}_$s -log $F/log.R1b_${h}_$s > $F/out.R1b_${h}_$s 2>&1; echo "R1b $h $s exit=$?"
  done
done
echo ALLDONE
