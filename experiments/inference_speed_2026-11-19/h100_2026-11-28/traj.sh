# Short trajectories with aot/kk for every benchmarked system, after the size-limit test (no GPU sharing).
. /root/trace-h100/env.sh; K=$R/kit; T=$R/traj; mkdir -p $T; cd $T
until grep -q LIMIT_DONE $R/logs/limit.log; do sleep 5; done
echo "start $(date -u +%FT%T) apps:[$(apps)]"
for spec in "cs10k 1 1 10" "cs20k 2 1 10" "cs41k 2 2 10" "cs102k 5 2 10" "cs205k 5 4 50" "cs410k 10 4 50" "cs819k 10 8 50" \
            "cs1638k 20 8 50" "cs3277k 20 16 50" "water 3 0 10" "water54k 5 0 10"; do
  set -- $spec; n=$1
  case $n in
    water*) a="-in $K/in.traj_water -var wr $2";;
    *) a="-in $K/in.traj -var rx $2 -var ry $3";;
  esac
  $MPI $LK $KK $a -var every $4 -var out $T/traj_$n.lammpstrj -var ps transformers_ace/aot -var model $PKG/$n.pt2 \
    -log $T/log.traj_$n > $T/out.traj_$n 2>&1; rc=$?
  nf=$(grep -c "ITEM: TIMESTEP" $T/traj_$n.lammpstrj 2>/dev/null)
  gzip -f $T/traj_$n.lammpstrj
  echo "$n exit=$rc frames=$nf $(ls -la $T/traj_$n.lammpstrj.gz | awk '{print $5}') bytes apps:[$(apps)] disk_free=$(df -h / | tail -1 | awk '{print $4}')"
done
sha256sum $T/*.gz > $T/sha256_traj.txt
echo "TRAJ_DONE $(date -u +%FT%T)"
