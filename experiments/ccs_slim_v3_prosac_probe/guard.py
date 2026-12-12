"""Constrain this CPU process tree's filesystem writes using Linux Landlock."""
import ctypes
import os
from pathlib import Path
import runpy
import sys

BASE = Path(__file__).resolve().parent


def protect():
    libc = ctypes.CDLL(None, use_errno=True)
    def checked(value):
        if value < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
        return value
    abi = checked(libc.syscall(444, 0, 0, 1))
    if abi < 3:
        raise RuntimeError("Linux Landlock ABI 3+ is required for this server's write isolation")
    rights = (1 << 1) | sum(1 << i for i in range(4, 15))
    class Beneath(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("rights", ctypes.c_uint64), ("fd", ctypes.c_int)]
    rule = ctypes.c_uint64(rights)
    fd = checked(libc.syscall(444, ctypes.byref(rule), ctypes.sizeof(rule), 0))
    try:
        for path, allowed in [(BASE, rights), (Path("/dev/null"), 1 << 1)]:
            d = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                data = Beneath(allowed, d)
                checked(libc.syscall(445, fd, 1, ctypes.byref(data), 0))
            finally:
                os.close(d)
        checked(libc.prctl(38, 1, 0, 0, 0))
        checked(libc.syscall(446, fd, 0))
    finally:
        os.close(fd)
    try:
        test = os.open(BASE.parents[1]/"utils/metrics.py", os.O_WRONLY)
    except PermissionError:
        pass
    else:
        os.close(test)
        raise RuntimeError("protected file accepted a writable handle")
    os.environ["PROSAC_WRITE_GUARD"] = f"Landlock ABI {abi}; writes restricted to probe subtree; protected-handle test PASS"


if __name__ == "__main__":
    protect()
    sys.argv = sys.argv[1:]
    if sys.argv[0] == "--pytest":
        import pytest
        raise SystemExit(pytest.main(sys.argv[1:]))
    runpy.run_path(sys.argv[0], run_name="__main__")
