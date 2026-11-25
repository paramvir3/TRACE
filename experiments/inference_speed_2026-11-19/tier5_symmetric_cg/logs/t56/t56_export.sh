# 5.6 (2026-11-25): per-rank packages (s52 flags), exported on pc38's GPU; capacities from the measured per-rank counts
# + ~10% (tier5_symmetric_cg/README.md, section H).
set -u
O=/home/bp443/pa483/tmp/t56; mkdir -p $O; cd /home/bp443/pa483/trace-speed
export PYTHONPATH=. TORCHINDUCTOR_CACHE_DIR=$HOME/pa483/cache/inductor TRITON_CACHE_DIR=$HOME/pa483/cache/triton TRACE_CG_CACHE=$HOME/pa483/cache/trace_cg PYTHONUNBUFFERED=1
P=~/venvs/trace-elec/bin/python; W=/home/bp443/pa483/water_bench
F="--dense-node-maps --spline-knots 1024 --fuse-edges --generated-cg --fused-node-chain --fused-attention --symmetric-cg --merged-value-out --cg-strategy auto"
echo "apps:[$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)]"
$P -m transformers_ace.aot_deploy --checkpoint training/h100_run/model_h100.pt --output $O/r52_10k.pt2 --type-map Cs Pb I --max-atoms 10752 --max-edges 107520 --max-local 5376 $F --device cuda > $O/r52_10k.export.log 2>&1 || echo FAIL 10k
$P -m transformers_ace.aot_deploy --checkpoint training/h100_run/model_h100.pt --output $O/r52_20k.pt2 --type-map Cs Pb I --max-atoms 18432 --max-edges 215040 --max-local 11264 $F --device cuda > $O/r52_20k.export.log 2>&1 || echo FAIL 20k
$P -m transformers_ace.aot_deploy --checkpoint $W/water_ccsd_june_projected.pt --output $O/r52_water.pt2 --type-map H O --max-atoms 16896 --max-edges 600064 --max-local 6144 $F --device cuda > $O/r52_water.export.log 2>&1 || echo FAIL water
grep -h "verify\|Wrote TRACE" $O/r52_*.export.log
echo EXPORTDONE
