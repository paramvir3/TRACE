"""A DataLoader worker hands its batch over as one tensor per data type, and the trainer gets the same items back.

Every tensor that a worker passes costs a socket connection of its own under Linux's ``file_descriptor`` sharing.  A batch
of 28 structures of MPtrj had 336 of them, and the training's main process spent most of its time on that (profile
of 2026-12-26: an RTX 5060 Ti was busy only 35 % of the time).
"""
import pytest
import torch

import train as T
from test_train_electrostatics import hydroxide, rocksalt, water, water_hydroxide_pair
from test_train_foundation import _frames


def same(a, b):
    assert list(a) == list(b)
    for key, x in a.items():
        y = b[key]
        assert type(x) is type(y), key
        if torch.is_tensor(x):
            assert x.dtype == y.dtype and x.shape == y.shape and torch.equal(x, y), key
        else:
            assert x == y or (x != x and y != y), key


def tensors(x):
    if torch.is_tensor(x):
        return 1
    if isinstance(x, dict):
        return sum(map(tensors, x.values()))
    return sum(map(tensors, x)) if isinstance(x, (list, tuple)) else 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_packing_loses_nothing(dtype):
    items = [T.AtomisticDataset(_frames(7, seed=2), 4.0, dtype=dtype)[i] for i in range(7)]
    items[3]["edge_index"], items[3]["edge_shift"] = torch.zeros(2, 0, dtype=torch.long), torch.zeros(0, 3, dtype=dtype)
    items[4]["t_S"] = items[4]["t_S"].T                      # not contiguous
    items[5]["note"], items[5]["charge"] = None, -1.25       # what is not a tensor, and a key that others lack
    packed = T.pack_items(items)
    assert tensors(packed) <= 3                              # floating point, integer, boolean
    back = T.unpack_items(packed)
    assert len(back) == 7
    for a, b in zip(items, back):
        same(a, b)


def test_the_items_of_the_electrostatics_too():
    data = T.AtomisticDataset([water(), hydroxide(), water_hydroxide_pair(), rocksalt()], 4.0, dtype=torch.float64, electrostatics=True)
    items = [data[i] for i in range(len(data))]
    for a, b in zip(items, T.unpack_items(T.pack_items(items))):
        same(a, b)


@pytest.mark.parametrize("workers", [0, 2])
def test_the_loader_gives_the_batches_of_the_plain_one(workers):
    data = T.AtomisticDataset(_frames(11, seed=3), 4.0)
    plain = torch.utils.data.DataLoader(data, batch_size=4, collate_fn=T.AtomisticDataset.collate_fn)
    loader = T.PackedLoader(data, batch_size=4, num_workers=workers)
    assert len(loader) == len(plain) == 3
    for _ in range(2):                                       # a second epoch as well
        batches = list(loader)
        assert [len(b) for b in batches] == [4, 4, 3]
        for a, b in zip(plain, batches):
            for x, y in zip(a, b):
                same(x, y)


def test_the_loader_draws_the_same_random_numbers():
    """The rotation of a structure comes from the worker's generator, the dropout from the main one: neither may move."""
    data = T.AtomisticDataset(_frames(6, seed=4), 4.0, random_rotation=True)
    got = []
    for make in (lambda: torch.utils.data.DataLoader(data, batch_size=3, collate_fn=T.AtomisticDataset.collate_fn, num_workers=2),
                 lambda: T.PackedLoader(data, batch_size=3, num_workers=2)):
        torch.manual_seed(5)
        loader = make()
        batches = [b for _, b in T._seeded_batches(loader, 1, 0)]
        got.append((batches, torch.rand(3)))
    assert torch.equal(got[0][1], got[1][1])
    for a, b in zip(got[0][0], got[1][0]):
        for x, y in zip(a, b):
            same(x, y)


def test_the_trainer_uses_it():
    source = open(T.__file__).read()
    assert source.count("PackedLoader(") >= 4 and " DataLoader(" not in source.replace("class PackedLoader(DataLoader)", "")
