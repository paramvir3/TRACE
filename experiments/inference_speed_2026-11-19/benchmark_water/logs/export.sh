set -u
cd /home/bp443/pa483/trace-speed
export PYTHONPATH=. TORCHINDUCTOR_CACHE_DIR=$HOME/pa483/cache/inductor TRITON_CACHE_DIR=$HOME/pa483/cache/triton TRACE_CG_CACHE=$HOME/pa483/cache/trace_cg PYTHONUNBUFFERED=1
P=~/venvs/trace-elec/bin/python; W=/home/bp443/pa483/water_bench
F="--dense-node-maps --spline-knots 1024 --fuse-edges --generated-cg --fused-node-chain --fused-attention"
$P -m transformers_ace.aot_deploy --checkpoint $W/water_ccsd_june_projected.pt --output $W/w1_water.pt2 --type-map H O --max-atoms 28672 --max-edges 1114112 --max-local 11664 $F --device cuda > $W/w1_water.export.log 2>&1 && echo EXPORTED || echo EXPORT_FAILED
