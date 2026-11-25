# 50k-atom multi-GPU study (2026-11-25), launched on pc10. T1: step-0 forces, pc10 + pc38 (per-rank packages) vs 1 GPU
# (whole-system package). T2: interleaved timing, configurations A (pc38), P (pc10), C (pc10 + pc38), 3 repeats, with
# the LAMMPS breakdown and the GPU memory peak (nvidia-smi every 0.5 s on both machines). Both GPUs idle before every run.
set -u
ulimit -n 65536
O=/home/bp443/pa483/tmp/t50; cd /home/bp443/pa483/symmetrix-h2h/run; rm -f $O/where
K=/home/bp443/pa483/lammps-trace/build-kk-aot/lmp; MG=/home/bp443/pa483/tmp/mg
MPI="mpirun --mca btl tcp,self --mca btl_tcp_if_include 10.185.91.0/24 --mca oob_tcp_if_include 10.185.91.0/24 -x OMP_NUM_THREADS=2 -x PATH -x LD_LIBRARY_PATH --bind-to none"
KK="-k on g 1 -sf kk -pk kokkos newton on neigh half"
apps10() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' '; }
apps38() { ssh -o BatchMode=yes phy-tcm-pc38 nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' '; }
idle() { until [ -z "$(apps10)" ] && [ -z "$(apps38)" ]; do echo "$(date -u +%T) waiting: pc10 [$(apps10)] pc38 [$(apps38)]"; sleep 120; done; }
host() { case $1 in A) echo "-np 1 --host phy-tcm-pc38:1";; P) echo "-np 1 --host phy-tcm-pc10:1";; C) echo "-np 2 --host phy-tcm-pc10:1,phy-tcm-pc38:1";; esac; }
pkg() { case $1 in A|P) echo $O/w50_$2.pt2;; *) echo $O/r50_$2.pt2;; esac; }
mem_start() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $O/mem10.$1 & M10=$!
              # 2026-11-25: fully detached (stdin, stdout, stderr redirected); the first version kept the ssh session open
              ssh -o BatchMode=yes phy-tcm-pc38 "nohup nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $O/mem38.$1 2>/dev/null < /dev/null & echo \$!" > $O/mem38pid; }
mem_stop() { kill $M10; ssh -o BatchMode=yes phy-tcm-pc38 "kill $(cat $O/mem38pid)"; echo "mem_peak_MiB pc10 $(sort -n $O/mem10.$1 | tail -1) pc38 $(sort -n $O/mem38.$1 | tail -1)"; }
echo "== T1 $(date -u +%T)"
for s in cs wat; do for c in A C; do
  idle
  case $s in cs) inp="-in $MG/in.f -var rx 5";; wat) inp="-in $O/in.water50k.f";; esac
  mem_start T1_${c}_$s
  $MPI $(host $c) $O/wrap.sh $K $KK $inp -var ps transformers_ace/aot -var model $(pkg $c $s) -var out $O/f.T1_${c}_$s -log $O/log.T1_${c}_$s > $O/out.T1_${c}_$s 2>&1; ex=$?
  echo "T1 $s $c exit=$ex $(grep -m1 'MPI tasks' $O/log.T1_${c}_$s | awk '{print $5"x"$9}') $(mem_stop T1_${c}_$s)"
done; done
echo "== T2 $(date -u +%T)"
for rep in 1 2 3; do for s in cs wat; do
  case $s in cs) inp="-in in.cspbi3 -var rx 5";; wat) inp="-in $O/in.water50k.t";; esac
  for c in A P C; do
    idle
    lg=$O/log.T2_${c}_${s}_r$rep
    mem_start T2_${c}_${s}_r$rep
    $MPI $(host $c) $O/wrap.sh $K $KK $inp -var ps transformers_ace/aot -var model $(pkg $c $s) -log $lg > $lg.out 2>&1; ex=$?
    echo "rep$rep $s $c exit=$ex loop=$(grep '^Loop time' $lg | tail -1 | awk '{print $4}') $(mem_stop T2_${c}_${s}_r$rep) apps10:[$(apps10)] apps38:[$(apps38)]"
  done
done; done
echo ALLDONE
