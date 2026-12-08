"""Keep the dictation processes' working sets in RAM under memory pressure.

When other work fills the machine's memory, the kernel swaps out and evicts
the pages of a process that sits idle between dictations. The next fn press
then waits on disk for every page the hotkey thread, the audio callback and
the overlay touch, and with the disk already saturated that stalled the whole
process for about 8 s: the audio stream was declared lost, the kernel dropped
the keyboard's events, and the dictation was ruined.

Each current mapping that holds memory (not a reserved ``---p`` hole, not a
GPU device mapping) is locked with ``mlock2(MLOCK_ONFAULT)``: a page is
pinned once touched, so what the process actually uses (tens to a few
hundred MB) stays resident, without faulting in the gigabytes of address
space it maps. ``mlockall`` would count every reserved hole against
``RLIMIT_MEMLOCK``, which the GPU worker's 11 GB of address space exceeds.
Mappings created later are not locked, so growth is never refused.

The GPU worker loads this file by path: it must not import the package.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
import os

logger = logging.getLogger(__name__)

MLOCK_ONFAULT = 1
# Pseudo-mappings that cannot or need not be locked.
_SKIPPED_SPECIAL = ("[vvar]", "[vvar_vclock]", "[vdso]", "[vsyscall]", "[uprobes]")


def _lockable_ranges(maps_text: str) -> list[tuple[int, int]]:
    """``(start, length)`` of each mapping in ``/proc/<pid>/maps`` text worth locking."""
    ranges: list[tuple[int, int]] = []
    for line in maps_text.splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) < 5:
            continue
        perms = fields[1]
        path = fields[5].strip() if len(fields) == 6 else ""
        if perms[:3] == "---":  # reserved address space, never backed
            continue
        if path.startswith("/dev/") or path.startswith("anon_inode:"):  # GPU / device memory
            continue
        if path in _SKIPPED_SPECIAL:
            continue
        start, end = (int(part, 16) for part in fields[0].split("-"))
        ranges.append((start, end - start))
    return ranges


def lock_resident_memory(label: str) -> bool:
    """Lock this process's current memory mappings on fault; log the outcome.

    Never raises: a refused lock (a low ``RLIMIT_MEMLOCK``, an old kernel or
    libc) leaves the process working as before. Returns True when every
    mapping was locked.
    """
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
        mlock2 = libc.mlock2
        with open("/proc/self/maps") as maps:
            ranges = _lockable_ranges(maps.read())
    except (OSError, AttributeError) as exc:
        logger.warning("Cannot keep the %s in RAM under memory pressure: %s", label, exc)
        return False
    mlock2.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
    locked = 0
    failed: list[str] = []
    for start, length in ranges:
        if mlock2(start, length, MLOCK_ONFAULT) == 0:
            locked += length
        else:
            failed.append(os.strerror(ctypes.get_errno()))
    if failed:
        logger.warning(
            "Kept part of the %s in RAM (%d MB of mappings); %d mappings refused (%s). "
            "Raise LimitMEMLOCK if dictation stalls when the machine is loaded",
            label,
            locked >> 20,
            len(failed),
            failed[0],
        )
        return False
    logger.info(
        "Keeping the %s in RAM under memory pressure (%d MB of mappings, locked on touch)",
        label,
        locked >> 20,
    )
    return True
