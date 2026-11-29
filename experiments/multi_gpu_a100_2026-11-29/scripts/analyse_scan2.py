"""Full-batch steps only: within each epoch drop the first step (its interval holds the previous validation) and the
last (a partial batch); median of the rest."""
import glob, json, os, statistics as st, sys, yaml
d, atoms = sys.argv[1], float(sys.argv[2])
print(f"{'run':16s} {'GPUs':>4s} {'struct/step':>11s} {'n':>3s} {'median ms':>9s} {'min-max ms':>15s} {'struct/s':>8s} {'atoms/s':>8s}")
for f in sorted(glob.glob(f"{d}/*.json")):
    name = os.path.basename(f)[:-5]; cfg = yaml.safe_load(open(f"{d}/{name}.yaml")); j = json.load(open(f))
    t = j["stamps"]; E = cfg["epochs"]; P = len(t) // E
    assert P * E == len(t), (name, len(t), E)
    full = [t[e*P + k] - t[e*P + k - 1] for e in range(1, E) for k in range(1, P - 1)]
    med = st.median(full); s = cfg["batch_size"] * cfg["grad_accum_steps"]
    print(f"{name:16s} {j['world']:4d} {s:11d} {len(full):3d} {med*1e3:9.1f} [{min(full)*1e3:6.1f},{max(full)*1e3:6.1f}] {s/med:8.1f} {s*atoms/med:8.0f}")
