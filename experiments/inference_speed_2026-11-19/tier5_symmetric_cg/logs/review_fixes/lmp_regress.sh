# LAMMPS regressions of the TRACE pair styles (2026-11-27). Arg 1: a label for the log.
set -u
ulimit -n 65536
cd /home/bp443/pa483/trace-speed-a2578a5
A=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader); [ -n "$A" ] && { echo "GPU BUSY: $A"; exit 3; }
export TRACE_LMP_KK=/home/bp443/pa483/lammps-trace/build-kk-aot/lmp TRACE_LMP_CPU=/home/bp443/pa483/lammps-trace/build-aot/lmp
export TRACE_PKG_CS=/home/bp443/pa483/tmp/t50/r50_cs.pt2 TRACE_PKG_WAT=/home/bp443/pa483/tmp/t50/r50_wat.pt2
export TRACE_MPIRUN='mpirun --timeout 120 --bind-to none' OMP_NUM_THREADS=2 PYTHONPATH=.
mkdir -p /home/bp443/pa483/tmp/lmp_regress
~/venvs/trace-elec/bin/python -m pytest -q -p no:cacheprovider -rA --basetemp=/home/bp443/pa483/tmp/lmp_regress/$1 tests/test_lammps_pair_regressions.py 2>&1 | grep -E '^(PASSED|FAILED|ERROR)|AssertionError|assert |passed|failed|Timeout|Error' | head -40
echo "leftover lmp: $(pgrep -u $(id -u) -f build-.*lmp | tr '\n' ' ')"
