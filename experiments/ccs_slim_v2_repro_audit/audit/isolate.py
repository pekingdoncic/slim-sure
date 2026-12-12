"""Linux Landlock write confinement. All project and dataset inputs outside the audit are read-only."""
import ctypes
import os
import platform
from pathlib import Path


def restrict_writes(work, devices=False, cuda_threads=None):
    if platform.machine() != "x86_64":
        raise RuntimeError("This launcher targets the x86_64 PRO 5000 server")
    libc = ctypes.CDLL(None, use_errno=True)
    def checked(fn, *args):
        result = fn(*args)
        if result < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
        return result

    abi = checked(libc.syscall, 444, 0, 0, 1)
    # filesystem.h: write, remove, make, cross-directory refer and truncate.
    mask = (1 << 1) | sum(1 << n for n in range(4, 13))
    if abi >= 2:
        mask |= 1 << 13
    if abi >= 3:
        mask |= 1 << 14
    rules = ctypes.c_uint64(mask)
    fd = checked(libc.syscall, 444, ctypes.byref(rules), ctypes.sizeof(rules), 0)
    class PathRule(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]
    allowed = [(Path(work).resolve(strict=True), mask), (Path("/dev/null"), 1 << 1)]
    # NVIDIA opens its own thread name under procfs with O_WRONLY|O_TRUNC.
    # A launcher and its future child have different /proc/<pid>/task inodes.
    # The GPU child tightens this inherited procfs permission to its own task subtree.
    if cuda_threads is not None:
        if cuda_threads not in ("launcher", "self"):
            raise ValueError("invalid CUDA process scope")
        proc = Path("/proc") if cuda_threads == "launcher" else Path("/proc/self/task")
        allowed.append((proc, (1 << 1) | ((1 << 14) if abi >= 3 else 0)))
    if devices:
        dev = Path("/dev")
        allowed += [(dev/"shm", mask)]
        allowed += [(p, 1 << 1) for p in [dev/"zero",dev/"tty",dev/"urandom",
                    dev/"dri", *dev.glob("nvidia*")] if p.exists()]
    try:
        for path, rights in allowed:
            descriptor = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                rule = PathRule(rights, descriptor)
                checked(libc.syscall, 445, fd, 1, ctypes.byref(rule), 0)
            finally:
                os.close(descriptor)
        checked(libc.prctl, 38, 1, 0, 0, 0)  # PR_SET_NO_NEW_PRIVS
        checked(libc.syscall, 446, fd, 0)
    finally:
        os.close(fd)
    return abi
