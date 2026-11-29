#!/bin/bash
source /workspace/venv/bin/activate
cd /workspace/bench
export PYTHONPATH=/workspace/trace
for c in A_1gpu_b8_acc1 B_1gpu_b4_acc2 D_1gpu_b8_acc2; do
  CUDA_VISIBLE_DEVICES=0 python /workspace/time_steps.py $c.yaml $c.json > $c.log 2>&1
done
for c in C_2gpu_b4_acc2 E_2gpu_b8_acc2; do
  torchrun --standalone --nproc_per_node 2 /workspace/time_steps.py $c.yaml $c.json > $c.log 2>&1
done
echo ALLDONE > done.flag
