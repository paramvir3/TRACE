#!/bin/bash
source /workspace/venv/bin/activate
cd /workspace/div
export PYTHONPATH=/workspace/trace
CUDA_VISIBLE_DEVICES=0 TRACE_SNAPSHOT=B_ref.pt python /workspace/time_steps.py B_1gpu_b4_acc2.yaml B_ref.json > B_ref.log 2>&1
CUDA_VISIBLE_DEVICES=1 TRACE_SNAPSHOT=B_rep.pt python /workspace/time_steps.py B_1gpu_b4_acc2.yaml B_rep.json > B_rep.log 2>&1
CUDA_VISIBLE_DEVICES=0 TRACE_SNAPSHOT=B_nudge.pt TRACE_NUDGE_STEP=1 python /workspace/time_steps.py B_1gpu_b4_acc2.yaml B_nudge.json > B_nudge.log 2>&1
TRACE_SNAPSHOT=C.pt torchrun --standalone --nproc_per_node 2 /workspace/time_steps.py C_2gpu_b4_acc2.yaml C.json > C.log 2>&1
echo ALLDONE > done.flag
