#!/bin/bash
source /workspace/venv/bin/activate; cd /workspace/scan; export PYTHONPATH=/workspace/trace
for b in 8 32 64 128 256; do
  CUDA_VISIBLE_DEVICES=0 python /workspace/time_steps.py b$b.yaml b$b.json > b$b.log 2>&1
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader >> mem.txt
done
for b in 64 128; do torchrun --standalone --nproc_per_node 2 /workspace/time_steps.py dp$b.yaml dp$b.json > dp$b.log 2>&1; done
echo DONE > done.flag
