"""Study locations, fixed comparison plan and read-only checks on the formal run."""
import datetime
import fcntl
import json
import os
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]
REPO = EXP.parents[1]
RUN = "v2_medium_01"
FORMAL = EXP / "reports" / "medium" / RUN
OUT = EXP / "outputs" / "diagnostics" / ("speed_" + RUN)
MODELS = ("p3_v2", "p4_v2")
SIDES = (1024, 1216)
WARMUP = 3
MEASURE = 20


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + "." + str(os.getpid()))
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def gate():
    state = read(FORMAL / "run.json")
    if state["status"] not in ("COMPLETE", "COMPLETE_WITH_GAPS"):
        return f"{RUN} {state['status']} {state.get('active', '')}"
    # A formal controller and any surviving child share an exclusive flock.
    # Read-only, non-blocking checks also account for later formal runs.
    for path in (EXP / "reports").glob("*/*/run.lock"):
        with path.open("rb") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return f"active formal lease {path.parent.name}"
    return None


def plan():
    for model in MODELS:
        for side in SIDES:
            for repeat, order in enumerate((("full","selective","deferred"),("deferred","selective","full")),1):
                for variant in order:
                    yield model, side, variant, repeat
            for variant in ("profile_full", "profile_deferred"):
                yield model, side, variant, 1


def arm_dir(model, side, variant, repeat):
    return OUT / "arms" / model / f"R{side}" / f"{variant}_{repeat}"
