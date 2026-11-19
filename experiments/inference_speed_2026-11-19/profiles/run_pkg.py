import math, sys, torch
sys.path.insert(0, "tools/speed")
from bench_aot import KEYS
from transformers_ace.aot import load_aot_force_program, pad_lammps_inputs
d = torch.load(sys.argv[2], weights_only=False)
raw = tuple(d[k].to("cuda") for k in KEYS)
inputs = pad_lammps_inputs(raw, int(math.ceil((raw[0].shape[0] + 2) / 64) * 64), int(math.ceil(raw[3].shape[1] / 1024) * 1024), 6.0)
run = load_aot_force_program(sys.argv[1], device_index=0)
for _ in range(20): run(*inputs)
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart()
for _ in range(int(sys.argv[3])): run(*inputs)
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
