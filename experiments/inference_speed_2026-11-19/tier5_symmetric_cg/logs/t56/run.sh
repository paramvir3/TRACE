# 5.6 (2026-11-25), launched on pc10: T1 correctness (step 0, forces) and T2 timing, 1 GPU (whole-system package)
# against 2 GPUs on two machines (per-rank packages). Both GPUs are checked idle before every run.
set -u
ulimit -n 65536   # 2026-11-25: Open MPI failed with "Too many open files" at the default soft limit (1024) on pc10
O=/home/bp443/pa483/tmp/t56; cd /home/bp443/pa483/symmetrix-h2h/run; rm -f $O/where
K=/home/bp443/pa483/lammps-trace/build-kk-aot/lmp; W=/home/bp443/pa483/water_bench; T=/home/bp443/pa483/tmp/t52
MG=/home/bp443/pa483/tmp/mg
MPI="mpirun --mca btl tcp,self --mca btl_tcp_if_include 10.185.91.0/24 --mca oob_tcp_if_include 10.185.91.0/24 -x OMP_NUM_THREADS=2 -x PATH -x LD_LIBRARY_PATH --bind-to none"
KK="-k on g 1 -sf kk -pk kokkos newton on neigh half"
apps10() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' '; }
apps38() { ssh -o BatchMode=yes phy-tcm-pc38 nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' '; }
idle() { until [ -z "$(apps10)" ] && [ -z "$(apps38)" ]; do echo "$(date -u +%T) waiting: pc10 [$(apps10)] pc38 [$(apps38)]"; sleep 120; done; }
host() { case $1 in A) echo "-np 1 --host phy-tcm-pc38:1";; P) echo "-np 1 --host phy-tcm-pc10:1";; B) echo "-np 2 --host phy-tcm-pc38:2";; C) echo "-np 2 --host phy-tcm-pc10:1,phy-tcm-pc38:1";; esac; }
pkg() { local c=$1 s=$2; case $c in A|P) echo $T/s52_$s.pt2;; *) echo $O/r52_$s.pt2;; esac; }
echo "== T1 $(date -u +%T)"
for s in 10k 20k water; do for c in A C; do
  idle
  case $s in water) inp="-in $W/in.water.f";; 10k) inp="-in $MG/in.f -var rx 1";; 20k) inp="-in $MG/in.f -var rx 2";; esac
  $MPI $(host $c) $O/wrap.sh $K $KK $inp -var ps transformers_ace/aot -var model $(pkg $c $s) -var out $O/f.T1_${c}_$s -log $O/log.T1_${c}_$s > $O/out.T1_${c}_$s 2>&1
  echo "T1 $s $c exit=$? $(grep -m1 'MPI tasks' $O/log.T1_${c}_$s | awk '{print $5"x"$9}')"
done; done
echo "== T2 $(date -u +%T)"
for rep in 1 2 3; do for s in 10k 20k water; do
  case $s in water) inp="-in $W/in.water.t";; 10k) inp="-in in.cspbi3 -var rx 1";; 20k) inp="-in in.cspbi3 -var rx 2";; esac
  for c in A P B C; do
    idle
    lg=$O/log.T2_${c}_${s}_r$rep
    $MPI $(host $c) $O/wrap.sh $K $KK $inp -var ps transformers_ace/aot -var model $(pkg $c $s) -log $lg > $lg.out 2>&1; ex=$?
    echo "rep$rep $s $c exit=$ex loop=$(grep '^Loop time' $lg | tail -1 | awk '{print $4}') pair=$(grep -A3 'MPI task timing breakdown' $lg | grep '^Pair' | awk '{print $5"/"$7}') comm=$(grep -A5 'MPI task timing breakdown' $lg | grep '^Comm' | awk '{print $5"/"$7}') apps10:[$(apps10)] apps38:[$(apps38)]"
  done
done; done
echo ALLDONE
