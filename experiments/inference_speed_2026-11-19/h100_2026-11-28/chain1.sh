# gate, then the two added exports (after the gate, so their memory peaks are not mixed with the gate's runs)
cd /root/trace-h100
bash kit/gate.sh > logs/gate.log 2>&1
bash kit/export_all.sh > logs/export2.log 2>&1
echo CHAIN1_DONE >> logs/gate.log
