"""``python -m trace_data.build``: an extxyz file or a zip of extxyz files (MPtrj's layout) into a store.

Pre-registered criteria (2026-12-03):
  B1  a zip of several members gives the frames of the sorted members, in file order, equal to ``ase.io.read`` of each;
  B2  ``--workers 2`` writes byte-identical array files to ``--workers 1`` (the parse is parallel, the order is not);
  B3  a plain extxyz file works the same way; the manifest records the input's md5 and size;
  B4  the stored energy is the extxyz ``energy=`` (raw), never another energy key such as ``mp2020_corrected_energy``.
"""

import hashlib
import io
import zipfile

import numpy as np
from ase.build import bulk
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write

from trace_data.build import build
from trace_data.store import StructureStore


def _member_text(material, n, seed):
    rng = np.random.default_rng(seed)
    frames = []
    for k in range(n):
        a = bulk("NaCl", "rocksalt", a=5.6 + 0.01 * k, cubic=True)
        a.positions += rng.normal(0.0, 0.03, a.positions.shape)
        a.calc = SinglePointCalculator(a, energy=-27.0 - k, forces=rng.normal(0, 0.1, (len(a), 3)),
                                       stress=rng.normal(0, 0.01, 6))
        a.info.update(material_id=material, ionic_step=k, mp2020_corrected_energy=-99.0 - k)
        frames.append(a)
    buf = io.StringIO()
    write(buf, frames, format="extxyz")
    return buf.getvalue()


def _zip(tmp_path):
    path = tmp_path / "set.zip"
    with zipfile.ZipFile(path, "w") as z:
        for name, n, seed in (("mp-3.extxyz", 2, 3), ("mp-1.extxyz", 3, 1), ("mp-2.extxyz", 1, 2)):
            z.writestr(name, _member_text(name[:-7], n, seed))
    return path


def test_zip_members_in_sorted_order_and_raw_energy(tmp_path):
    src = _zip(tmp_path)
    build(src, tmp_path / "s1", group_key="material_id", workers=1)
    st = StructureStore(tmp_path / "s1")
    expected = []
    with zipfile.ZipFile(src) as z:
        for name in sorted(z.namelist()):
            expected += read(io.StringIO(z.read(name).decode()), index=":", format="extxyz")
    assert len(st) == len(expected) == 6
    for f, a in enumerate(expected):
        b = st.atoms(f)
        assert np.array_equal(a.positions, b.positions)
        assert np.array_equal(a.get_forces(), b.get_forces())
        assert a.get_potential_energy() == b.get_potential_energy()
        assert b.get_potential_energy() != a.info["mp2020_corrected_energy"]
        assert st.group_names[int(st.array("group")[f])] == a.info["material_id"]


def test_parallel_build_is_byte_identical(tmp_path):
    src = _zip(tmp_path)
    build(src, tmp_path / "s1", group_key="material_id", workers=1)
    build(src, tmp_path / "s2", group_key="material_id", workers=2)
    names = sorted(p.name for p in (tmp_path / "s1").glob("*.bin"))
    assert names
    for name in names:
        assert (tmp_path / "s1" / name).read_bytes() == (tmp_path / "s2" / name).read_bytes(), name


def test_plain_extxyz_and_source_record(tmp_path):
    path = tmp_path / "one.extxyz"
    path.write_text(_member_text("mp-9", 4, 9))
    manifest = build(path, tmp_path / "s", group_key="material_id", workers=1)
    assert manifest["n_frames"] == 4
    assert manifest["source"]["md5"] == hashlib.md5(path.read_bytes()).hexdigest()
    assert manifest["source"]["bytes"] == path.stat().st_size
    assert manifest["group_names"] == ["mp-9"]
