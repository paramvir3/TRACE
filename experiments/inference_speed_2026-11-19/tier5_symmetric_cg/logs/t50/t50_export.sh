# 50k-atom multi-GPU study (2026-11-25): whole-system and per-rank packages, full flag set (5.1 + 5.7 + 5.2 + G-2b),
# exported on pc38's GPU. Capacities: counts from count50k.py + ~9%.
set -u
O=/home/bp443/pa483/tmp/t50; mkdir -p $O; cd /home/bp443/pa483/trace-speed
export PYTHONPATH=. TORCHINDUCTOR_CACHE_DIR=$HOME/pa483/cache/inductor TRITON_CACHE_DIR=$HOME/pa483/cache/triton TRACE_CG_CACHE=$HOME/pa483/cache/trace_cg PYTHONUNBUFFERED=1
P=~/venvs/trace-elec/bin/python; W=/home/bp443/pa483/water_bench; C=training/h100_run/model_h100.pt
F="--dense-node-maps --spline-knots 1024 --fuse-edges --generated-cg --fused-node-chain --fused-attention --symmetric-cg --merged-value-out --cg-strategy auto --fused-softmax"
echo "apps:[$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)]"
x() { $P -m transformers_ace.aot_deploy --output $O/$1.pt2 --max-local $2 --max-atoms $3 --max-edges $4 $5 $F --device cuda > $O/$1.export.log 2>&1 && echo "$1 ok $(grep -c '\[ok\]' $O/$1.export.log) checks" || echo "$1 FAILED"; }
x w50_cs   51200 75776 1064960 "--checkpoint $C --type-map Cs Pb I"
x r50_cs   27648 39936 532480  "--checkpoint $C --type-map Cs Pb I"
x w50_wat  54000 98304 5447680 "--checkpoint $W/water_ccsd_june_projected.pt --type-map H O"
x r50_wat  28672 65536 2738176 "--checkpoint $W/water_ccsd_june_projected.pt --type-map H O"
sed 's/replicate       3 3 3/replicate       5 5 5/' $W/in.water.t > $O/in.water50k.t
sed 's/replicate       3 3 3/replicate       5 5 5/' $W/in.water.f > $O/in.water50k.f
grep -c "5 5 5" $O/in.water50k.t $O/in.water50k.f
echo EXPORTDONE
