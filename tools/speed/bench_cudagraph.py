"""Can the exported TRACE package be captured as one CUDA graph, and what does replay save? (2026-11-19)

Loads a package exported by bench_aot.py, pads its input exactly as bench_aot does, then:
1. times plain calls (CUDA events);
2. captures one call in torch.cuda.CUDAGraph on static input buffers, replays it, checks the replayed outputs equal
   the plain call's (float32: atomics make the order of additions non-deterministic, so to round-off) and that a
   replay after changing the static positions in place follows the new positions;
3. times replays.

    python tools/speed/bench_cudagraph.py PACKAGE.pt2 INPUT.pt R_MAX [MAX_ATOMS MAX_EDGES]
"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_aot import KEYS  # noqa: E402
from transformers_ace.aot import load_aot_force_program, pad_lammps_inputs  # noqa: E402


def timed(fn, reps=200):
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(reps):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / reps


def stream_capsule(stream: torch.cuda.Stream):
    """A PyCapsule holding the raw cudaStream_t, the form AOTIModelPackageLoader.boxed_run takes."""
    import ctypes

    new = ctypes.pythonapi.PyCapsule_New
    new.restype, new.argtypes = ctypes.py_object, [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    return new(ctypes.c_void_p(stream.cuda_stream), None, None)


def rel(a, b):
    return float((a - b).abs().max()) / max(float(b.abs().max()), 1e-30)


def main():
    pkg, inp, r_max = sys.argv[1], sys.argv[2], float(sys.argv[3])
    d = torch.load(inp, weights_only=False)
    raw = tuple(d[k].to("cuda") for k in KEYS)
    max_atoms = int(sys.argv[4]) if len(sys.argv) > 4 else int(math.ceil((raw[0].shape[0] + 2) / 64) * 64)
    max_edges = int(sys.argv[5]) if len(sys.argv) > 5 else int(math.ceil(raw[3].shape[1] / 1024) * 1024)
    static = [t.clone() for t in pad_lammps_inputs(raw, max_atoms=max_atoms, max_edges=max_edges, r_max=r_max)]
    loader = load_aot_force_program(Path(pkg), device_index=0, single_threaded=True).loader
    stream = torch.cuda.Stream()
    capsule = stream_capsule(stream)

    def run(*x):                               # always on `stream`, the stream the graph is captured on
        with torch.cuda.stream(stream):
            return tuple(loader.boxed_run(list(x), capsule))

    plain = [t.clone() for t in run(*static)]
    t_plain = timed(lambda: run(*static))
    torch.cuda.synchronize()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = tuple(loader.boxed_run(list(static), capsule))
    graph.replay()
    torch.cuda.synchronize()
    print("replay vs plain (energy, forces, virial):", [f"{rel(o, p):.1e}" for o, p in zip(out, plain)])
    pos0 = static[1].clone()
    static[1].add_(0.01 * torch.randn_like(static[1]) * (static[-1][:, None] > 0))
    graph.replay()
    moved = [t.clone() for t in out]
    fresh = run(*static)
    print("replay after moving atoms vs a plain call:", [f"{rel(o, p):.1e}" for o, p in zip(moved, fresh)],
          " (energy changed by", float(moved[0] - plain[0]), "eV)")
    static[1].copy_(pos0)
    t_graph = timed(graph.replay)
    print(f"plain {t_plain:.3f} ms   graph replay {t_graph:.3f} ms   saved {t_plain - t_graph:.3f} ms")


if __name__ == "__main__":
    main()
