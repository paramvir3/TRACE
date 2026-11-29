#!/bin/bash
source /workspace/venv/bin/activate; cd /workspace/mp; export PYTHONPATH=/workspace/trace
until [ -f /workspace/scan/prof.flag ]; do sleep 10; done
python -I /workspace/sample_mptrj.py /workspace/mptrj_dl/mptrj.zip mptrj_sample.extxyz 1500 4000 2026 > sample.log 2>&1
for c in m_b32 m_b128 m_b128_nondet; do CUDA_VISIBLE_DEVICES=0 python /workspace/time_steps.py $c.yaml $c.json > $c.log 2>&1; done
torchrun --standalone --nproc_per_node 2 /workspace/time_steps.py m_dp128.yaml m_dp128.json > m_dp128.log 2>&1
echo DONE > done.flag
