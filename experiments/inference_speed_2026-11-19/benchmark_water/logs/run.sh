set -u
W=/home/bp443/pa483/water_bench; cd $W
K=$HOME/pa483/lammps-trace/build-kk-aot/lmp; L=$HOME/pa483/lammps-trace/build-aot/lmp; B=$HOME/pa483/trace-speed/lammps_bench/pkg
KK="-k on g 1 -sf kk -pk kokkos newton on neigh half"; export OMP_NUM_THREADS=2
M=$W/w1_water.pt2; P="-var ps transformers_ace/aot"
apps() { echo "apps:[$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr "\n" " ")] load:$(cut -d" " -f1 /proc/loadavg)"; }
# 1. force check
$L -in in.water.f $P -var model $M -var out $W/f_cpu.txt -log $W/log.f_cpu > out.f_cpu 2>&1; echo "force cpu exit=$?"
$K $KK -in in.water.f $P -var model $M -var out $W/f_kk.txt -log $W/log.f_kk > out.f_kk 2>&1; echo "force kk exit=$?"
# 2. timing (idle GPU), trained w1 and untrained d416, interleaved
for rep in 1 2 3; do for pk in w1 d416; do m=$M; [ $pk = d416 ] && m=$B/d416_water.pt2
  for code in cpu kk; do lg=$W/log.t_${code}_${pk}
    if [ $code = cpu ]; then $L -in in.water.t $P -var model $m -log $lg > $lg.out 2>&1; else $K $KK -in in.water.t $P -var model $m -log $lg > $lg.out 2>&1; fi
    echo "rep$rep $pk $code $(grep "^Loop time" $lg | tail -1 | awk "{print \$4}") $(apps)"
  done; done; done
# 3. NVE
nve() { local code=$1 dt=$2 n=$3 th=$4 lg=$W/log.nve_$1_$2; local v="-in in.water.nve -var dt $dt -var n $n -var th $th -log $lg $P -var model $M"
  if [ $code = cpu ]; then $L $v > $lg.out 2>&1; else $K $KK $v > $lg.out 2>&1; fi
  echo "$(date -u +%H:%M) nve $code dt=$dt exit=$? $(grep "^Loop time" $lg | cut -c1-60) dangerous0=$(grep -c "Dangerous builds = 0" $lg)"; }
nve kk 0.0005 20000 200; nve kk 0.00025 40000 400; nve cpu 0.0005 20000 200
echo ALLDONE
