"""Tests for linux_whisper.memlock — keeping the working set resident."""

from __future__ import annotations

import ctypes

import pytest

from linux_whisper import memlock

_MAPS = """\
55d0c0000000-55d0c0021000 r--p 00000000 103:02 123 /usr/bin/python3.12
55d0c0021000-55d0c0300000 r-xp 00021000 103:02 123 /usr/bin/python3.12
55d0c1000000-55d0c2000000 rw-p 00000000 00:00 0 [heap]
7f0000000000-7f0040000000 ---p 00000000 00:00 0
7f0040000000-7f0041000000 rw-p 00000000 00:00 0
7f0041000000-7f0042000000 rw-s 00000000 00:06 77 /dev/dri/renderD128
7f0042000000-7f0042100000 rw-s 00000000 00:0f 88 anon_inode:[kfd]
7ffd00000000-7ffd00021000 rw-p 00000000 00:00 0 [stack]
7ffd000fe000-7ffd00100000 r--p 00000000 00:00 0 [vvar]
7ffd00100000-7ffd00102000 r-xp 00000000 00:00 0 [vdso]
ffffffffff600000-ffffffffff601000 --xp 00000000 00:00 0 [vsyscall]
"""


def test_lockable_ranges_skip_holes_devices_and_pseudo_mappings():
    ranges = memlock._lockable_ranges(_MAPS)
    assert ranges == [
        (0x55D0C0000000, 0x21000),
        (0x55D0C0021000, 0x2DF000),
        (0x55D0C1000000, 0x1000000),
        (0x7F0040000000, 0x1000000),
        (0x7FFD00000000, 0x21000),
    ]


class _FakeMlock2:
    """Callable that, like a ctypes function, accepts an ``argtypes`` attribute."""

    def __init__(self, libc: _FakeLibc) -> None:
        self.libc = libc

    def __call__(self, start, length, flags):
        self.libc.calls.append((start, length, flags))
        if start in self.libc.fail_at:
            ctypes.set_errno(12)
            return -1
        return 0


class _FakeLibc:
    def __init__(self) -> None:
        self.calls: list[tuple[int, int, int]] = []
        self.fail_at: set[int] = set()
        self.mlock2 = _FakeMlock2(self)


@pytest.fixture
def fake_libc(monkeypatch):
    libc = _FakeLibc()
    monkeypatch.setattr(memlock.ctypes, "CDLL", lambda *a, **k: libc)
    ranges = [(0x1000, 0x2000), (0x9000, 0x1000)]
    monkeypatch.setattr(memlock, "_lockable_ranges", lambda _text: ranges)
    return libc


def test_locks_every_range_on_fault(fake_libc, caplog):
    caplog.set_level("INFO")
    assert memlock.lock_resident_memory("test process") is True
    assert fake_libc.calls == [(0x1000, 0x2000, 1), (0x9000, 0x1000, 1)]
    assert "Keeping the test process in RAM" in caplog.text


def test_refused_range_is_reported_not_raised(fake_libc, caplog):
    fake_libc.fail_at = {0x9000}
    assert memlock.lock_resident_memory("test process") is False
    assert "1 mappings refused" in caplog.text


def test_missing_libc_function_is_reported(monkeypatch, caplog):
    monkeypatch.setattr(memlock.ctypes, "CDLL", lambda *a, **k: object())
    assert memlock.lock_resident_memory("test process") is False
    assert "Cannot keep the test process in RAM" in caplog.text
