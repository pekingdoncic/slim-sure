"""Fixed R1216 comparison on one exclusive device, independent of the formal run."""
import math
import subprocess
from pathlib import Path
from study import EXP, MODELS, RUN, gate

OUT = EXP / "outputs" / "diagnostics" / ("capacity60_" + RUN)
HEADROOM = 10.0
# Both arms reserve the same 4 GiB between allocator ceiling and whole-process cap.
ALLOCATOR_LIMITS = {44: 40.0, 60: 56.0}
PROFILES = (("full", 4), ("selective", 4), ("full", 8), ("selective", 8))
CASES = {f"g{cap}_b{micro}_{mode}": (cap, micro, mode)
         for cap in ALLOCATOR_LIMITS for mode, micro in PROFILES}


def plan():
    paired = []
    for i, (mode, micro) in enumerate(PROFILES):
        budgets = (44, 60) if i % 2 == 0 else (60, 44)
        paired.extend(f"g{cap}_b{micro}_{mode}" for cap in budgets)
    for model in MODELS:
        for rep, sequence in ((1, paired), (2, reversed(paired))):
            for case in sequence:
                yield model, 1216, case, rep


def arm_dir(model, side, case, repeat):
    if model not in MODELS or side != 1216 or case not in CASES or repeat not in (1, 2):
        raise ValueError("unregistered R1216 budget trial")
    return OUT / "arms" / model / f"R{side}" / f"{case}_{repeat}"


def allocator_target(cap, free, own, reserved):
    if cap not in ALLOCATOR_LIMITS or not all(math.isfinite(x) and x >= 0 for x in (free, own, reserved)):
        raise ValueError("invalid capacity study memory reading or budget")
    non_allocator = max(0.0, own - reserved)
    process_limit = min(cap, own + free - HEADROOM)
    return max(0.0, min(ALLOCATOR_LIMITS[cap], process_limit - non_allocator))


def other_compute_pids(own_pid=None):
    # nvidia-smi queries NVML and does not create a CUDA compute context.
    raw = subprocess.run(["nvidia-smi", "-i", "0", "--query-compute-apps=pid",
                          "--format=csv,noheader,nounits"], text=True, capture_output=True,
                         check=True, timeout=12).stdout
    return {int(line.strip()) for line in raw.splitlines() if line.strip()} - {own_pid}


def exclusive_blocker(own_pid=None):
    formal = gate()
    if formal:
        return formal
    try:
        others = other_compute_pids(own_pid)
        if others:
            return f"GPU 0 has other compute processes {sorted(others)}"
        if own_pid is None:
            raw = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=memory.free",
                                  "--format=csv,noheader,nounits"], text=True, capture_output=True,
                                 check=True, timeout=12).stdout
            free = float(raw.strip()) / 1024
            # Leave room to initialize the context before installing the allocator ceiling.
            if not math.isfinite(free) or free < HEADROOM+1:
                return f"GPU 0 free {free:.3f} GiB; waiting for CUDA context headroom"
        # The live guard records any in-trial headroom breach as a failed measurement.
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return f"GPU 0 telemetry unavailable ({exc})"
    return None


def take_shared_prior_lease(handle):
    import fcntl
    try:
        fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True
