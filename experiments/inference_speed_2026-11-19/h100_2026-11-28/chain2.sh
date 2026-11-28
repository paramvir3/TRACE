# After the exports: the full gate once more (clean), and the timing only if the gate passes.
cd /root/trace-h100
until grep -q CHAIN1_DONE logs/gate.log 2>/dev/null; do sleep 10; done
mv logs/gate.log logs/chain1_marker.log
bash kit/gate.sh > logs/gate.log 2>&1
if grep -q "G2 exit=0 8 passed" logs/gate.log && grep -q "ALL PASS" out/gate_e2e.log && ! grep -q "FAIL" out/gate_e2e.log \
   && [ "$(grep -c '^== ' out/gate_e2e.log)" = 8 ]; then
  echo "GATE PASSED, starting bench" >> logs/gate.log
  bash kit/bench.sh "cs10k cs20k cs41k cs102k cs205k cs410k cs819k cs1638k cs3277k water water54k" > logs/bench.log 2>&1
else
  echo "GATE NOT PASSED, no bench" >> logs/gate.log
fi
echo CHAIN2_DONE >> logs/gate.log
