#!/bin/bash
source /workspace/venv/bin/activate
cd /workspace/bench2
export PYTHONPATH=/workspace/trace
for rep in 1 2 3; do
  for pair in S_b4 W_b8 W_b16 W_b32; do
    k=${pair%%_*}; b=${pair#*_}
    one=${k}1_$b; two=${k}2_$b
    if [ $((rep % 2)) -eq 1 ]; then order="$one $two"; else order="$two $one"; fi
    for c in $order; do
      if [[ $c == *2_* ]]; then
        torchrun --standalone --nproc_per_node 2 /workspace/time_steps.py $c.yaml ${c}_r$rep.json > ${c}_r$rep.log 2>&1
      else
        CUDA_VISIBLE_DEVICES=0 python /workspace/time_steps.py $c.yaml ${c}_r$rep.json > ${c}_r$rep.log 2>&1
      fi
      nvidia-smi --query-gpu=index,clocks.sm,temperature.gpu --format=csv,noheader >> clocks.txt; uptime >> load.txt
    done
  done
done
echo ALLDONE > done.flag
