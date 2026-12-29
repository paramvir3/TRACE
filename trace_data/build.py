"""Build a structure store from an extxyz file or a zip of extxyz files (MPtrj: one member per material).

    python -m trace_data.build mptrj.zip mptrj_store --group-key material_id --workers 8

Members are taken in sorted order and their frames in file order; ``--workers`` parses members in parallel and keeps
that order, so the store is byte-identical for any worker count.  The energy stored is the one ASE reads as the
structure's energy (the extxyz ``energy=``); other keys such as ``mp2020_corrected_energy`` stay unused.
"""

import argparse
import hashlib
import io
import multiprocessing
import time
import zipfile
from pathlib import Path

from trace_data.store import write_store


def _md5(path, block=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


_OPEN = {}


def _parse_member(args):
    """One member's frames.  The archive is opened once per process: reading MPtrj's 145,923-entry index costs
    0.85 s, parsing a member 4 ms (measured 2026-12-03)."""
    zip_path, name = args
    from ase.io import read

    if zip_path not in _OPEN:
        _OPEN[zip_path] = zipfile.ZipFile(zip_path)
    text = _OPEN[zip_path].read(name).decode()
    return read(io.StringIO(text), index=":", format="extxyz")


def _frames(path, workers, progress):
    from ase.io import iread

    if not zipfile.is_zipfile(path):
        yield from iread(str(path), index=":", format="extxyz")
        return
    with zipfile.ZipFile(path) as z:
        names = sorted(n for n in z.namelist() if not n.endswith("/"))
    jobs = [(str(path), n) for n in names]
    t0 = time.perf_counter()
    if workers <= 1:
        results = map(_parse_member, jobs)
        pool = None
    else:
        pool = multiprocessing.get_context("spawn").Pool(workers)
        results = pool.imap(_parse_member, jobs, chunksize=64)
    try:
        for k, frames in enumerate(results, 1):
            yield from frames
            if progress and k % 5000 == 0:
                print(f"  {k}/{len(names)} members, {time.perf_counter() - t0:.0f} s", flush=True)
    finally:
        if pool is not None:
            pool.close()
            pool.join()


def build(src, out_dir, group_key="material_id", workers=1, progress=False):
    src = Path(src)
    source = {"file": src.name, "bytes": src.stat().st_size, "md5": _md5(src)}
    return write_store(_frames(src, int(workers), progress), out_dir, group_key=group_key, source=source)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("src")
    p.add_argument("out_dir")
    p.add_argument("--group-key", default="material_id")
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args(argv)
    t = time.perf_counter()
    m = build(a.src, a.out_dir, a.group_key, a.workers, progress=True)
    print(f"{m['n_frames']} frames, {m['n_atoms']} atoms, {len(m['group_names'])} groups, "
          f"md5 {m['source']['md5']}, {time.perf_counter() - t:.0f} s")


if __name__ == "__main__":
    main()
