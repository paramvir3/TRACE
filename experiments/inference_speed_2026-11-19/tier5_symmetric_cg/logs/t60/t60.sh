# 2026-11-26: V1 pressure tensor at step 0; T-small timing of the float32 return at 10-20k; NPT 2 GPUs vs 1 GPU.
set -u
ulimit -n 65536
O=/home/bp443/pa483/tmp/t50; V=/home/bp443/pa483/tmp/t60; mkdir -p $V; cd $V
K=/home/bp443/pa483/lammps-trace/build-kk-aot/lmp
MPI="mpirun --mca btl tcp,self --mca btl_tcp_if_include 10.185.91.0/24 --mca oob_tcp_if_include 10.185.91.0/24 -x OMP_NUM_THREADS=2 -x PATH -x LD_LIBRARY_PATH --bind-to none --mca btl_tcp_sndbuf 4194304 --mca btl_tcp_rcvbuf 4194304 --mca btl_tcp_eager_limit 524288 --mca btl_tcp_rndv_eager_limit 524288 --mca btl_tcp_max_send_size 524288"
H1="-np 1 --host phy-tcm-pc38:1"; H2="-np 2 --host phy-tcm-pc10:1,phy-tcm-pc38:1"
KK() { echo "-k on g 1 -sf kk -pk kokkos newton $1 neigh half"; }
CS=/home/bp443/pa483/symmetrix-h2h/data.NVT; WD=/home/bp443/pa483/symmetrix-h2h/water.lammps-data
T56=/home/bp443/pa483/tmp/t56; T52=/home/bp443/pa483/tmp/t52
apps() { echo "pc10[$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')] pc38[$(ssh -o BatchMode=yes phy-tcm-pc38 nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')]"; }
sys() { case $1 in cs50) echo "$CS 5 1 1|Cs Pb I|$O/w50_cs.pt2|$O/r50_cs.pt2";; wat50) echo "$WD 5 5 5|H O|$O/w50_wat.pt2|$O/r50_wat.pt2";;
        cs10) echo "$CS 1 1 1|Cs Pb I|$T52/s52_10k.pt2|$T56/r52_10k.pt2";; cs20) echo "$CS 2 1 1|Cs Pb I|$T52/s52_20k.pt2|$T56/r52_20k.pt2";;
        wat12) echo "$WD 3 3 3|H O|$T52/s52_water.pt2|$T56/r52_water.pt2";; esac; }
echo "== V1 $(date -u +%T) $(apps)"
for s in cs50 wat50 cs10 cs20 wat12; do
  IFS='|' read geo types w r <<< "$(sys $s)"; set -- $geo; d=$1; rx=$2; ry=$3; rz=$4
  case $s in *50) cfgs="A_on C_on C_off A_off";; *) cfgs="A_on C_on C_off";; esac
  for cfg in $cfgs; do
    h=${cfg%_*}; nw=${cfg#*_}; H=$H1; pk=$w; [ $h = C ] && { H=$H2; pk=$r; }
    $MPI $H $K $(KK $nw) -in $V/in.v -var data $d -var rx $rx -var ry $ry -var rz $rz -var nw $nw -var types "$types" -var ps transformers_ace/aot -var model $pk -var out $V/f.V1_${cfg}_$s -log $V/log.V1_${cfg}_$s > $V/out.V1_${cfg}_$s 2>&1
    echo "V1 $s $cfg exit=$?"
  done
done
echo "== T-small $(date -u +%T)"
cd /home/bp443/pa483/symmetrix-h2h/run
for rep in 1 2 3; do for s in cs10 cs20 wat12; do for nw in on off; do
  IFS='|' read geo types w r <<< "$(sys $s)"
  case $s in cs10) inp="-in $O/f32/in.cspbi3.noff -var rx 1"; inon="-in in.cspbi3 -var rx 1";; cs20) inp="-in $O/f32/in.cspbi3.noff -var rx 2"; inon="-in in.cspbi3 -var rx 2";;
             wat12) sed 's/^newton          on$/newton          off/' /home/bp443/pa483/water_bench/in.water.t > $V/in.water.t.noff; inp="-in $V/in.water.t.noff"; inon="-in /home/bp443/pa483/water_bench/in.water.t";; esac
  [ $nw = on ] && inp=$inon
  lg=$V/log.T_${nw}_${s}_r$rep
  $MPI $H2 $K $(KK $nw) $inp -var ps transformers_ace/aot -var model $r -log $lg > $lg.out 2>&1
  echo "rep$rep $s newton-$nw exit=$? loop=$(grep '^Loop time' $lg | tail -1 | awk '{print $4}') comm=$(grep -A6 'MPI task timing breakdown' $lg | grep '^Comm' | tail -1 | awk '{print $5}') pair=$(grep -A6 'MPI task timing breakdown' $lg | grep '^Pair' | tail -1 | awk '{print $5}') $(apps)"
done; done; done
echo "== NPT $(date -u +%T)"
cd $V
for s in cs50 wat50; do
  IFS='|' read geo types w r <<< "$(sys $s)"; set -- $geo; d=$1; rx=$2; ry=$3; rz=$4
  case $s in cs50) md="-var T 400.0 -var seed 1428 -var dt 0.002 -var n 2500 -var th 10";; wat50) md="-var T 300.0 -var seed 1428 -var dt 0.0005 -var n 10000 -var th 20";; esac
  for cfg in A_on C_off; do
    h=${cfg%_*}; nw=${cfg#*_}; H=$H1; pk=$w; [ $h = C ] && { H=$H2; pk=$r; }
    lg=$V/log.NPT_${cfg}_$s
    $MPI $H $K $(KK $nw) -in $V/in.npt -var data $d -var rx $rx -var ry $ry -var rz $rz -var nw $nw -var types "$types" -var ps transformers_ace/aot -var model $pk $md -log $lg > $lg.out 2>&1
    echo "NPT $s $cfg exit=$? $(grep '^Loop time' $lg | cut -c1-55) dangerous0=$(grep -c 'Dangerous builds = 0' $lg) $(apps)"
  done
done
echo ALLDONE
