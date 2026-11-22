#!/bin/bash
echo "rank $OMPI_COMM_WORLD_RANK on $(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}" >> /home/bp443/pa483/water_bench/mg/where.C
exec "$@"
