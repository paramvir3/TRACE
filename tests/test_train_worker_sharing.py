"""DataLoader workers and the open-file limit.

A training batch is a list of per-structure dicts (``AtomisticDataset.collate_fn``), about 1,000 CPU tensors for an
MPtrj batch of 4,096 atoms. On Linux torch's default sharing strategy, ``file_descriptor``, passes each tensor from
a worker through one file descriptor. With the usual soft limit of 1,024 open files, the workers fail with
"Too many open files" and the loader hangs. macOS uses ``file_system``, so no Mac test sees it.
``prepare_worker_sharing`` raises the soft limit to the hard limit. If the hard limit is still below the need, it
switches to ``file_system``. The fakes below stand in for ``resource`` and ``torch.multiprocessing``, so the three
branches run on any OS.
"""
import train


class FakeResource:
    RLIMIT_NOFILE = 7

    def __init__(self, soft, hard):
        self.limits = (soft, hard)
        self.set_calls = []

    def getrlimit(self, which):
        assert which == self.RLIMIT_NOFILE
        return self.limits

    def setrlimit(self, which, limits):
        assert which == self.RLIMIT_NOFILE
        self.set_calls.append(limits)
        self.limits = limits


class FakeMP:
    def __init__(self, strategy="file_descriptor"):
        self.strategy = strategy

    def get_sharing_strategy(self):
        return self.strategy

    def set_sharing_strategy(self, name):
        self.strategy = name


def test_soft_limit_raised_to_hard_and_strategy_kept():
    res, mp = FakeResource(1024, 1048576), FakeMP()
    train.prepare_worker_sharing(8, resource_module=res, mp=mp)
    assert res.set_calls == [(1048576, 1048576)]
    assert mp.strategy == "file_descriptor"


def test_small_hard_limit_switches_to_file_system():
    res, mp = FakeResource(1024, 4096), FakeMP()
    train.prepare_worker_sharing(8, resource_module=res, mp=mp)
    assert res.limits == (4096, 4096)
    assert mp.strategy == "file_system"


def test_no_workers_changes_nothing():
    res, mp = FakeResource(1024, 1048576), FakeMP()
    train.prepare_worker_sharing(0, resource_module=res, mp=mp)
    assert res.set_calls == [] and mp.strategy == "file_descriptor"


def test_file_system_strategy_left_alone():
    """macOS: file_system already; a large enough soft limit is not touched."""
    res, mp = FakeResource(1048576, 1048576), FakeMP("file_system")
    train.prepare_worker_sharing(8, resource_module=res, mp=mp)
    assert res.set_calls == [] and mp.strategy == "file_system"
