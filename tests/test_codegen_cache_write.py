"""The generated-kernel cache is shared (TRACE_CG_CACHE; pc10 and pc38 share one home), so a kernel source must be
published by one atomic replace: an export importing it while another writes it must see the old or the new file,
never a truncated one (review of 2026-11-27)."""
import builtins
import io
from pathlib import Path


def test_publish_never_writes_the_cache_file_in_place(tmp_path, monkeypatch):
    from transformers_ace.cg_codegen import publish_source

    target = tmp_path / "trace_cg_0123.py"
    target.write_text("old = 1\n")
    real_open = io.open

    def guarded(file, mode="r", *args, **kwargs):
        if isinstance(file, (str, Path)) and Path(file) == target and any(c in mode for c in "wa+x"):
            raise AssertionError(f"the published cache file was opened in place (mode {mode!r})")
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(io, "open", guarded)
    monkeypatch.setattr(builtins, "open", guarded)
    publish_source(target, "new = 2\n")
    assert target.read_text() == "new = 2\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == [target.name]      # no temporary file left behind


def test_both_generators_publish_through_it():
    import inspect

    from transformers_ace import cg_codegen, chain_codegen

    for module in (cg_codegen, chain_codegen):
        source = inspect.getsource(module.build if module is cg_codegen else module.build_chain)
        assert "publish_source(" in source and ".write_text(" not in source, module.__name__
