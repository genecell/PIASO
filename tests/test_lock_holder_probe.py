"""``conftest.lock_holder``: which process holds a lock on a file.

Three test files ask the kernel which process has a store open (F_GETLK on the bytes a SQLite connection
locks). F_GETLK takes C's ``struct flock``, whose fields stand in another order on Linux and on macOS. Each
of the three packed Linux's layout itself, so on a Mac the call failed (reported 2026-11-16). The layout is
now chosen in one place, ``conftest.flock_layout``.

The locks here are taken with ``fcntl.lockf``, which fills the structure in C, so these tests compare the
layout written down in conftest.py with the kernel's own on whichever system they run.
"""
from __future__ import annotations

import os
import sqlite3
import subprocess
import sys

import pytest

fcntl = pytest.importorskip("fcntl")                      # no such module on Windows

from conftest import flock_layout, lock_holder  # noqa: E402

pytestmark = pytest.mark.skipif(flock_layout() is None,
                                reason=f"the layout of struct flock is not known for {sys.platform}")

# Takes a shared lock on `length` bytes of a file from byte `start`, says so, and waits to be killed.
HOLD = """
import fcntl, os, sys, time
fd = os.open(sys.argv[1], os.O_RDWR)
fcntl.lockf(fd, fcntl.LOCK_SH, int(sys.argv[3]), int(sys.argv[2]))
print("held", flush=True)
time.sleep(120)
"""


def _file(tmp_path):
    f = tmp_path / "locked.bin"
    f.write_bytes(b"\0" * 4096)
    return f


def test_the_layout_is_known_on_linux_and_on_macos():
    assert flock_layout("linux") is not None and flock_layout("darwin") is not None
    assert flock_layout("linux") != flock_layout("darwin")
    assert flock_layout("win32") is None
    for fmt, order in (flock_layout("linux"), flock_layout("darwin")):
        assert sorted(order) == ["len", "pid", "start", "type", "whence"] and len(fmt) == len(order)


def test_the_lock_of_another_process_is_reported_with_its_pid_and_its_range(tmp_path):
    f = _file(tmp_path)
    holder = subprocess.Popen([sys.executable, "-c", HOLD, str(f), "100", "50"],
                              stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "held"
        assert lock_holder(f, 100, 50) == holder.pid                  # the bytes it locked: 100 to 149
        assert lock_holder(f, 149, 1000) == holder.pid                # a range that begins at its last byte
        assert lock_holder(f, 0, 101) == holder.pid                   # a range that ends at its first byte
        assert lock_holder(f, 150, 1000) == 0                         # the bytes after it
        assert lock_holder(f, 0, 100) == 0                            # the bytes before it
        assert lock_holder(f) == 0                                    # SQLite's range, far above
    finally:
        holder.kill()
        holder.wait()
    assert lock_holder(f, 100, 50) == 0                               # a lock ends with its process


def test_the_tests_own_lock_is_seen_because_a_new_process_asks(tmp_path):
    f = _file(tmp_path)
    fd = os.open(f, os.O_RDWR)
    try:
        fcntl.lockf(fd, fcntl.LOCK_SH, 510, 0x40000002)               # the default range, beyond the file's end
        assert lock_holder(f) == os.getpid()
        fcntl.lockf(fd, fcntl.LOCK_UN, 510, 0x40000002)
        assert lock_holder(f) == 0
    finally:
        os.close(fd)


def test_a_sqlite_connection_in_wal_mode_holds_its_database_while_it_is_open(tmp_path):
    """What the tests that call ``lock_holder(store)`` rely on."""
    p = tmp_path / "s.db"
    c = sqlite3.connect(str(p))
    try:
        assert c.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
        c.execute("CREATE TABLE t(x)")
        c.execute("INSERT INTO t VALUES (1)")
        c.commit()
        assert c.execute("SELECT count(*) FROM t").fetchone()[0] == 1
        assert lock_holder(p) == os.getpid()
    finally:
        c.close()
    assert lock_holder(p) == 0
