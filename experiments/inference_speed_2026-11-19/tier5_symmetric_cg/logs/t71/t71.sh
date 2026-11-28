# 2026-11-27, after the review fixes (5b50019): short 2-GPU NVE (C_off, seed 7) against t70s same-seed runs.
# CsPbI3 51,200: 400 K, 2 fs, 2,500 steps (5 ps). Water 54,000: 300 K, 0.5 fs, 5,000 steps (2.5 ps).
set -u
ulimit -n 65536
O=/home/bp443/pa483/tmp/t50; V=/home/bp443/pa483/tmp/t71; mkdir -p $V; cd $V
K=/home/bp443/pa483/lammps-trace/build-kk-aot/lmp
MPI="mpirun --mca btl tcp,self --mca btl_tcp_if_include 10.185.91.0/24 --mca oob_tcp_if_include 10.185.91.0/24 -x OMP_NUM_THREADS=2 -x PATH -x LD_LIBRARY_PATH --bind-to none --mca btl_tcp_sndbuf 4194304 --mca btl_tcp_rcvbuf 4194304 --mca btl_tcp_eager_limit 524288 --mca btl_tcp_rndv_eager_limit 524288 --mca btl_tcp_max_send_size 524288"
H1="-np 1 --host phy-tcm-pc38:1"; H2="-np 2 --host phy-tcm-pc10:1,phy-tcm-pc38:1"
KK() { echo "-k on g 1 -sf kk -pk kokkos newton $1 neigh half"; }
CS=/home/bp443/pa483/symmetrix-h2h/data.NVT; WD=/home/bp443/pa483/symmetrix-h2h/water.lammps-data
apps() { echo "pc10[$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')] pc38[$(ssh -o BatchMode=yes phy-tcm-pc38 nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')]"; }
waitfree() { while [ "$(apps)" != "pc10[] pc38[] " ] && [ "$(apps)" != "pc10[] pc38[]" ]; do echo "$(date -u +%T) busy $(apps), waiting"; sleep 120; done; }
seed=7
for s in cs50 wat50; do
  case $s in
    cs50) geo="$CS 5 1 1"; types="Cs Pb I"; r=$O/r50_cs.pt2; md="-var T 400.0 -var dt 0.002 -var n 2500 -var th 10";;
    wat50) geo="$WD 5 5 5"; types="H O"; r=$O/r50_wat.pt2; md="-var T 300.0 -var dt 0.0005 -var n 5000 -var th 20";;
  esac
  set -- $geo
  waitfree
  lg=$V/log.nve_C_off_${s}_s$seed
  echo "$(date -u +%T) start $s seed $seed C_off"
  $MPI $H2 $K $(KK off) -in /home/bp443/pa483/tmp/t70/in.nve -var data $1 -var rx $2 -var ry $3 -var rz $4 -var nw off -var types "$types" -var ps transformers_ace/aot -var model $r -var seed $seed $md -log $lg > $lg.out 2>&1
  echo "$(date -u +%T) $s seed $seed C_off exit=$? $(grep "^Loop time" $lg | cut -c1-60) dangerous0=$(grep -c "Dangerous builds = 0" $lg) lost=$(grep -ci "lost atoms" $lg) $(apps)"
done
echo ALLDONE
