#!/bin/bash
echo "rank $OMPI_COMM_WORLD_RANK on $(hostname) $(date -u +%H:%M:%S)" >> /home/bp443/pa483/tmp/mgt/where
exec "$@"
