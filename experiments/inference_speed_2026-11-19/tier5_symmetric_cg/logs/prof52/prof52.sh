set -u
O=/home/bp443/pa483/tmp/prof52; mkdir -p $O; cd /home/bp443/pa483/symmetrix-h2h/run
K=/home/bp443/pa483/lammps-trace/build-kk-aot/lmp; KK="-k on g 1 -sf kk -pk kokkos newton on neigh half"; export OMP_NUM_THREADS=2
NSYS=/usr/local/cuda-13.4/bin/nsys; W=/home/bp443/pa483/water_bench; T=/home/bp443/pa483/tmp/t52
echo "apps:[$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)]"
for sys in cs10k water; do
  case $sys in cs10k) a="-in in.cspbi3 -var rx 1"; pk=$T/s52_10k.pt2;; water) a="-in $W/in.water.t"; pk=$T/s52_water.pt2;; esac
  $NSYS profile -t cuda,nvtx -o $O/p52_$sys --force-overwrite true --export sqlite $K $KK $a -var ps transformers_ace/aot -var model $pk -log $O/log.$sys > $O/out.$sys 2>&1
  $NSYS stats -r cuda_gpu_kern_sum --format csv -o $O/p52_$sys $O/p52_$sys.sqlite > /dev/null 2>&1
  echo "$sys loop=$(grep '^Loop time' $O/log.$sys | tail -1 | awk '{print $4}') apps:[$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)]"
done
python3 /home/bp443/pa483/tmp/t5/gaps2.py $O/p52_cs10k.sqlite; python3 /home/bp443/pa483/tmp/t5/gaps2.py $O/p52_water.sqlite
echo ALLDONE
