"""Run the same two seeded CPU workers sequentially and concurrently in separate paths."""
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main(root):
    here = Path(__file__).resolve().parent
    cpus = sorted(os.sched_getaffinity(0))[-2:]
    def worker(item):
        model, tag, core = item
        d = root / "cpu" / tag / model
        d.mkdir(parents=True, exist_ok=True)
        begin = time.monotonic()
        with (d/"console.log").open("w") as f:
            proc = subprocess.run(["taskset","-c",str(core),sys.executable,str(here/"cpu_worker.py"),model,str(d)],
                                  stdout=f, stderr=subprocess.STDOUT)
        end = time.monotonic()
        if proc.returncode:
            raise RuntimeError(f"CPU worker {model}/{tag}: {(d/'console.log').read_text()[-2200:]}")
        return dict(start=begin, end=end, **json.loads((d/"result.json").read_text()))
    models = ("p3_v2", "p4_v2")
    serial = [worker((name,"serial",core)) for name,core in zip(models,cpus)]
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        parallel = list(pool.map(worker, [(name,"parallel",core) for name,core in zip(models,cpus)]))
    overlap = min(r["end"] for r in parallel)-max(r["start"] for r in parallel)
    assert overlap > 0
    for a,b in zip(serial,parallel):
        assert a["model"] == b["model"] and a["state_sha256"] == b["state_sha256"]
    result = dict(status="PASS", devices="CPU only", overlap_seconds=overlap, serial=serial, parallel=parallel)
    (root/"cpu_validation.json").write_text(json.dumps(result, indent=2))
    print("CPU pass", [(r["model"],r["deferred_scalar_counts"]) for r in serial], "overlap", overlap)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
