#!/bin/bash
echo "rank $OMPI_COMM_WORLD_RANK on $(hostname) $(date -u +%T)" >> /home/bp443/pa483/tmp/t56/where
exec "$@"
