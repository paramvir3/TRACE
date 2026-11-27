# 2026-11-27: resume of t70.sh after pc10 shut down during "wat50 seed 2027 C_off" (cut at ~step 13,000 of 50,000;
# its partial log kept as log.nve_C_off_wat50_s2027.interrupted). Same settings; only the five remaining runs.
set -u
ulimit -n 65536
O=/home/bp443/pa483/tmp/t50; V=/home/bp443/pa483/tmp/t70; cd $V
K=/home/bp443/pa483/lammps-trace/build-kk-aot/lmp
MPI="mpirun --mca btl tcp,self --mca btl_tcp_if_include 10.185.91.0/24 --mca oob_tcp_if_include 10.185.91.0/24 -x OMP_NUM_THREADS=2 -x PATH -x LD_LIBRARY_PATH --bind-to none --mca btl_tcp_sndbuf 4194304 --mca btl_tcp_rcvbuf 4194304 --mca btl_tcp_eager_limit 524288 --mca btl_tcp_rndv_eager_limit 524288 --mca btl_tcp_max_send_size 524288"
H1="-np 1 --host phy-tcm-pc38:1"; H2="-np 2 --host phy-tcm-pc10:1,phy-tcm-pc38:1"
KK() { echo "-k on g 1 -sf kk -pk kokkos newton $1 neigh half"; }
CS=/home/bp443/pa483/symmetrix-h2h/data.NVT; WD=/home/bp443/pa483/symmetrix-h2h/water.lammps-data
apps() { echo "pc10[$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')] pc38[$(ssh -o BatchMode=yes phy-tcm-pc38 nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')]"; }
waitfree() { while [ "$(apps)" != "pc10[] pc38[] " ] && [ "$(apps)" != "pc10[] pc38[]" ]; do echo "$(date -u +%T) busy $(apps), waiting"; sleep 120; done; }
for job in "2027 wat50 C_off" "31415 cs50 A_on" "31415 cs50 C_off" "31415 wat50 A_on" "31415 wat50 C_off"; do
  set -- $job; seed=$1; s=$2; cfg=$3
  case $s in
    cs50) geo="$CS 5 1 1"; types="Cs Pb I"; w=$O/w50_cs.pt2; r=$O/r50_cs.pt2; md="-var T 400.0 -var dt 0.002 -var n 25000 -var th 10";;
    wat50) geo="$WD 5 5 5"; types="H O"; w=$O/w50_wat.pt2; r=$O/r50_wat.pt2; md="-var T 300.0 -var dt 0.0005 -var n 50000 -var th 20";;
  esac
  set -- $geo
  h=${cfg%_*}; nw=${cfg#*_}; H=$H1; pk=$w; [ $h = C ] && { H=$H2; pk=$r; }
  waitfree
  lg=$V/log.nve_${cfg}_${s}_s$seed
  echo "$(date -u +%T) start $s seed $seed $cfg"
  $MPI $H $K $(KK $nw) -in $V/in.nve -var data $1 -var rx $2 -var ry $3 -var rz $4 -var nw $nw -var types "$types" -var ps transformers_ace/aot -var model $pk -var seed $seed $md -log $lg > $lg.out 2>&1
  echo "$(date -u +%T) $s seed $seed $cfg exit=$? $(grep '^Loop time' $lg | cut -c1-60) dangerous0=$(grep -c 'Dangerous builds = 0' $lg) lost=$(grep -ci 'lost atoms' $lg) $(apps)"
done
echo ALLDONE
