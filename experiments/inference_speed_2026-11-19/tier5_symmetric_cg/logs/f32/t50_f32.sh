# float32 reverse communication of the ghost forces (newton off), 2026-11-25. R1 step-0 forces; R3 timing (interleaved
# newton on vs off, 3 repeats); R2 10 ps NVE on 2 GPUs. Open MPI M2 transport.
set -u
ulimit -n 65536
O=/home/bp443/pa483/tmp/t50; F=$O/f32; mkdir -p $F; cd /home/bp443/pa483/symmetrix-h2h/run
for f in /home/bp443/pa483/tmp/mg/in.f $O/in.water50k.f in.cspbi3 $O/in.water50k.t $O/nve/in.cs50k $O/nve/in.water50k; do
  b=$(basename $f); sed 's/^newton          on$/newton          off/' $f > $F/$b.noff; echo "$b: $(grep -c '^newton          off' $F/$b.noff) newton-off line"
done
K=/home/bp443/pa483/lammps-trace/build-kk-aot/lmp
MPI="mpirun --mca btl tcp,self --mca btl_tcp_if_include 10.185.91.0/24 --mca oob_tcp_if_include 10.185.91.0/24 -x OMP_NUM_THREADS=2 -x PATH -x LD_LIBRARY_PATH --bind-to none --mca btl_tcp_sndbuf 4194304 --mca btl_tcp_rcvbuf 4194304 --mca btl_tcp_eager_limit 524288 --mca btl_tcp_rndv_eager_limit 524288 --mca btl_tcp_max_send_size 524288"
ON="-k on g 1 -sf kk -pk kokkos newton on neigh half"; OFF="-k on g 1 -sf kk -pk kokkos newton off neigh half"
H1="-np 1 --host phy-tcm-pc38:1"; H2="-np 2 --host phy-tcm-pc10:1,phy-tcm-pc38:1"
apps() { echo "pc10[$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')] pc38[$(ssh -o BatchMode=yes phy-tcm-pc38 nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')]"; }
echo "== R1 $(date -u +%T) $(apps)"
for s in cs wat; do
  case $s in cs) inp="-in $F/in.f.noff -var rx 5";; wat) inp="-in $F/in.water50k.f.noff";; esac
  $MPI $H2 $K $OFF $inp -var ps transformers_ace/aot -var model $O/r50_$s.pt2 -var out $F/f.R1_C_$s -log $F/log.R1_C_$s > $F/out.R1_C_$s 2>&1; echo "R1 2gpu-off $s exit=$?"
  $MPI $H1 $K $OFF $inp -var ps transformers_ace/aot -var model $O/w50_$s.pt2 -var out $F/f.R1_A_$s -log $F/log.R1_A_$s > $F/out.R1_A_$s 2>&1; echo "R1 1gpu-off $s exit=$?"
done
echo "== R3 $(date -u +%T)"
for rep in 1 2 3; do for s in cs wat; do for nw in on off; do
  case $s in cs) b=in.cspbi3; v="-var rx 5";; wat) b=in.water50k.t; v="";; esac
  if [ $nw = on ]; then inp="-in $( [ $s = cs ] && echo in.cspbi3 || echo $O/in.water50k.t ) $v"; P=$ON; else inp="-in $F/$b.noff $v"; P=$OFF; fi
  lg=$F/log.R3_${nw}_${s}_r$rep
  $MPI $H2 $K $P $inp -var ps transformers_ace/aot -var model $O/r50_$s.pt2 -log $lg > $lg.out 2>&1
  echo "rep$rep $s newton-$nw exit=$? loop=$(grep '^Loop time' $lg | tail -1 | awk '{print $4}') comm=$(grep -A6 'MPI task timing breakdown' $lg | grep '^Comm' | tail -1 | awk '{print $5"/"$7}') pair=$(grep -A6 'MPI task timing breakdown' $lg | grep '^Pair' | tail -1 | awk '{print $5"/"$7}') $(apps)"
done; done; done
echo "== R2 $(date -u +%T)"
cd $O/nve
for s in cs wat; do
  case $s in cs) inp="-in $F/in.cs50k.noff -var dt 0.002 -var n 5000 -var th 10";; wat) inp="-in $F/in.water50k.noff -var dt 0.0005 -var n 20000 -var th 20";; esac
  lg=$F/log.R2_nve_C_$s
  $MPI $H2 $K $OFF $inp -var ps transformers_ace/aot -var model $O/r50_$s.pt2 -log $lg > $lg.out 2>&1
  echo "R2 $s exit=$? $(grep '^Loop time' $lg | cut -c1-60) dangerous0=$(grep -c 'Dangerous builds = 0' $lg) lost=$(grep -ci 'lost atoms' $lg) $(apps)"
done
echo ALLDONE
