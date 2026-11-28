# Wait for round 2 to end, stop bench.sh (mine), then run rounds 3-5 with bench2.sh (no TorchScript above 102,400 atoms).
cd /root/trace-h100
until grep -q "^rep2 water54k aot" logs/bench.log; do sleep 0.2; done
B=$(pgrep -f "^bash kit/bench.sh"); kill $B; sleep 0.5
for p in $(pgrep -f "^mpirun --allow-run-as-root --timeout 3600"); do kill -9 $p; done; sleep 2
rm -f out/log.*_r3 out/log.*_r3.out out/log.*_r3.mem
echo "switched $(date -u +%T): bench.sh stopped after round 2 (pid $B); rounds 3-5 by bench2.sh" >> logs/bench.log
REPS="3 4 5" TS_LARGE="" bash kit/bench2.sh "cs10k cs20k cs41k cs102k cs205k cs410k cs819k cs1638k cs3277k water water54k" > logs/bench2.log 2>&1
