# 2026-11-27 (after the review fixes; tags fx_), as section O: LAMMPS run 0 on pc10 + pc38 against the float64 training model.
set -u
ulimit -n 65536
R=/home/bp443/pa483/tmp/e2e; cd $R
K=/home/bp443/pa483/lammps-trace/build-kk-aot/lmp
MPI="mpirun --mca btl tcp,self --mca btl_tcp_if_include 10.185.91.0/24 --mca oob_tcp_if_include 10.185.91.0/24 -x OMP_NUM_THREADS=2 -x PATH -x LD_LIBRARY_PATH --bind-to none --mca btl_tcp_sndbuf 4194304 --mca btl_tcp_rcvbuf 4194304 --mca btl_tcp_eager_limit 524288 --mca btl_tcp_rndv_eager_limit 524288 --mca btl_tcp_max_send_size 524288 -np 2 --host phy-tcm-pc10:1,phy-tcm-pc38:1"
apps() { echo "pc10[$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')] pc38[$(ssh -o BatchMode=yes phy-tcm-pc38 nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')]"; }
echo "start $(date -u +%T) $(apps)"
for sys in cs_CPI cs_CPIrattled water trans; do
  case $sys in
    water) D=e2e_water; types="H O"; p50=/home/bp443/pa483/tmp/t50/r50_wat.pt2; p52=/home/bp443/pa483/tmp/t56/r52_water.pt2;;
    trans) D=e2e_trans; types="H O"; p50=/home/bp443/pa483/tmp/t50/r50_wat.pt2; p52=/home/bp443/pa483/tmp/t56/r52_water.pt2;;
    *) D=e2e_$sys; types="Cs Pb I"; p50=/home/bp443/pa483/tmp/t50/r50_cs.pt2; p52=/home/bp443/pa483/tmp/t56/r52_10k.pt2;;
  esac
  for f in $D/*.data; do name=$(basename $f .data)
    case $name in f.*|log.*|out.*) continue;; esac
    for tag in fx_r50_on fx_r50_off fx_r52_on fx_r52_off; do
      case $tag in *r50*) pk=$p50;; *) pk=$p52;; esac
      nw=${tag##*_}
      timeout 600 $MPI $K -k on g 1 -sf kk -pk kokkos newton $nw neigh half -in in.e2e2 -var nw $nw -var data $f -var ps transformers_ace/aot -var model $pk -var types "$types" -var out $D/f.$tag.$name -log $D/log.$tag.$name > $D/out.$tag.$name 2>&1
      rc=$?; echo "$sys $name $tag exit=$rc procs=$(grep -c 'on 2 procs' $D/log.$tag.$name)"
    done
  done
done
echo "end $(date -u +%T) $(apps)"
echo ALLDONE
