"""One isolated worker. Train with the production loop from a verified immutable stage checkpoint."""
import argparse
from collections import defaultdict
from contextlib import ExitStack, nullcontext
from hashlib import sha256
from pathlib import Path
import shutil
import sys
import time
import traceback
from unittest.mock import patch

from study import EXP, FORMAL, MEASURE, MODELS, OUT, REPO, RUN, SIDES, WARMUP, arm_dir, gate, now, read, write


def profile_report(prof, directory):
    keys = prof.key_averages()
    waits = {x.key:dict(count=x.count, self_cpu_ms=x.self_cpu_time_total/1000)
             for x in keys if any(s in x.key.lower() for s in
             ("_local_scalar_dense", "aten::item", "synchronize", "memcpy", "selective_scan"))}
    kernels = defaultdict(float)
    for event in prof.events():
        if event.device_type.name == "CUDA":
            kernels[event.name] += event.device_time_total/1000
    if not kernels:
        raise RuntimeError("CUPTI returned no GPU activities for this update")
    total = sum(kernels.values())
    scan = sum(v for k,v in kernels.items() if "selective_scan" in k.lower() or "selectivescan" in k.lower())
    result = dict(scope="one unfrozen optimizer update including metrics transfer", events=waits,
                  cuda_event_ms=total, named_selective_scan_cuda_ms=scan,
                  top_cuda_events_ms=sorted(kernels.items(), key=lambda kv:-kv[1])[:20],
                  top_self_cpu_ms=[(x.key,x.self_cpu_time_total/1000) for x in
                                   sorted(keys,key=lambda x:-x.self_cpu_time_total)[:20]])
    write(directory / "profile.json", result)
    prof.export_chrome_trace(str(directory / "trace.json.gz"))


def run(a, directory, guard, *, micro=4, cache_dir=None):
    import numpy as np
    import torch
    from experiments.ccs_slim_v2.common import code_identity, sha
    from experiments.ccs_slim_v2.training import trainer
    from experiments.ccs_slim_v2.training.worker import unpack
    from variants import deferred_metrics

    state = read(FORMAL/"run.json")
    if code_identity(REPO) != state["science"]["code"]:
        raise ValueError("scientific source differs from the completed Medium run")
    formal_out = EXP/"outputs"/"medium"/RUN
    study_hash = sha256()
    for filename in ("measure.py","variants.py","study.py"):
        study_hash.update(filename.encode())
        study_hash.update((Path(__file__).parent/filename).read_bytes())
    source = formal_out/a.model/"R1024"/"checkpoint_last.ckpt"
    key = str(source.relative_to(formal_out))
    expected = state["stages"][f"{a.model}/R1024/train"]["artifacts"][key]
    if sha(source) != expected:
        raise ValueError(f"checkpoint failed its original receipt: {source}")
    template = read(formal_out/a.model/f"R{a.side}"/"job.json")
    if template["identity"] != state["identity"] or template["cfg"] != state["science"]["configs"][a.model]:
        raise ValueError("formal job differs from its recorded inputs")
    if template["precision"] != "bfloat16" or template["cfg"]["effective_batch_size"] != 16:
        raise ValueError("study requires BF16 and 16 pairs per update")
    if micro not in (4, 8):
        raise ValueError("only the registered timing microbatches are supported")
    allocator_limit = getattr(guard, "reserved_limit", 40.0)
    opts = unpack(template["options"])
    opts.vram_cap_gib = guard.cap
    opts.report = directory/"report"
    opts.mode = "smoke"  # only the before/after development checks use the small subset
    opts.log_every = 100
    (opts.report/"calibration").mkdir(parents=True,exist_ok=True)
    for f in (FORMAL/"calibration").glob("texture_R*.json"):
        shutil.copyfile(f,opts.report/"calibration"/f.name)
    cache = OUT/"data_index" if cache_dir is None else cache_dir
    cache.mkdir(exist_ok=True)
    for f in Path(template["cache"]).glob("*.npy"):
        link=cache/f.name
        if not link.exists():
            link.symlink_to(f.resolve())
    if not (cache/"order_166_0.npy").is_file():
        raise ValueError("missing verified sampler order")
    profile = a.variant.startswith("profile_")
    early, total = state["science"]["budget"]
    base, total = early, early+total
    measured = 1 if profile else MEASURE
    end = base + WARMUP + measured
    job = dict(template, action="train", formal=False, start=base, end=end, total=total, micro=micro,
               checkpointing="selective" if a.variant=="selective" else "full", previous=str(source),
               cache=str(cache), report=str(opts.report), directory=str(directory), precision="bfloat16")
    job["options"] = {**job["options"], "mode":"smoke", "report":str(opts.report), "log_every":100,
                      "vram_cap_gib":guard.cap}
    write(directory/"diagnostic_job.json",job)
    if (directory/"checkpoint_last.ckpt").exists():
        raise FileExistsError("diagnostic attempts require a fresh directory")

    original_loader = trainer.loader
    original_save = trainer.save_checkpoint
    clock = {}
    ids = sha256()
    examples = sha256()
    positions = []
    ctx = {"prof": None, "captured": False}
    effective = job["cfg"]["effective_batch_size"]

    def observed_loader(*args,**kwargs):
        for host in original_loader(*args,**kwargs):
            if profile and len(positions) == WARMUP*effective and ctx["prof"] is None:
                if torch.profiler.ProfilerActivity.CUDA not in torch.profiler.supported_activities():
                    raise RuntimeError("CUDA profiler unavailable")
                ctx["prof"] = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                                torch.profiler.ProfilerActivity.CUDA])
                ctx["prof"].start()
            fields = [host[k].numpy().astype("<i8",copy=False) for k in ("position","row_id","pair_id")]
            for column in fields:
                ids.update(column.tobytes())
            # Example-major order gives the same digest for micro 4 and micro 8.
            examples.update(np.stack(fields, axis=1).astype("<i8",copy=False).tobytes())
            positions.extend(host["position"].tolist())
            yield host

    def timed_save(path,payload):
        value = original_save(path,payload)
        step = payload["step"]
        if path == directory/"checkpoint_last.ckpt" and step not in clock:
            clock[step] = time.perf_counter()
        return value

    original_append = trainer.append
    def observed_append(path, record):
        value = original_append(path, record)
        if path == directory/"training.jsonl" and ctx["prof"] is not None and not ctx["captured"]:
            ctx["prof"].stop()
            ctx["captured"] = True
        return value

    with ExitStack() as stack:
        if a.variant in ("deferred","profile_deferred"):
            stack.enter_context(deferred_metrics())
        stack.enter_context(patch.object(trainer,"loader",observed_loader))
        stack.enter_context(patch.object(trainer,"save_checkpoint",timed_save))
        stack.enter_context(patch.object(trainer,"append",observed_append))
        try:
            summary=trainer.train_stage(opts,job["cfg"],job,guard)
        finally:
            if ctx["prof"] is not None and not ctx["captured"]:
                ctx["prof"].stop()
    if profile:
        if not ctx["captured"]:
            raise RuntimeError("missing profiling interval")
        profile_report(ctx["prof"],directory)
    import json
    rows=[json.loads(line) for line in (directory/"training.jsonl").read_text().splitlines()]
    if [x["step"] for x in rows] != list(range(base+1,end+1)) or positions != list(range(base*effective,end*effective)):
        raise ValueError("actual committed steps or visited positions differ from the study plan")
    if not all(r["finite"] and not r["warm"] and r["micro_batch"]==micro and r["accumulation"]*micro==16 for r in rows):
        raise ValueError("expected real unfrozen updates with effective batch 16")
    if set(summary["development_status"].values()) != {"PASS"}:
        raise ValueError("development subset failed")
    guard.poll()
    memory = guard.snapshot()
    if memory["reserved_gib"]>allocator_limit or memory["peak_process_gib"]>guard.cap or memory["min_free_gib"]<10:
        raise ValueError("recorded memory envelope exceeded")
    return dict(status="PASS", model=a.model, side=a.side, variant=a.variant, repeat=a.repeat,
                diagnostic_code=study_hash.hexdigest(), sample_order_sha=examples.hexdigest(),
                checkpoint_sha=expected, code=state["science"]["code"], pair_order_sha=ids.hexdigest(),
                start=base, end=end, warmup=WARMUP, measured=measured, first_position=positions[0],
                last_position=positions[-1], effective=effective, precision=job["precision"], micro=micro,
                accumulation=effective//micro, process_cap_gib=guard.cap, allocator_limit_gib=allocator_limit,
                seconds=[clock[k]-clock[k-1] for k in range(base+WARMUP+1,end+1)],
                losses=[r["loss"] for r in rows], gradient_norms=[r["grad_norm"] for r in rows],
                memory=memory,torch_version=torch.__version__,device=torch.cuda.get_device_name(0),
                completed=now(), scope="diagnostic, includes metrics transfer and per-update checkpoint")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("model",choices=MODELS);p.add_argument("side",type=int,choices=SIDES)
    p.add_argument("variant",choices=["full","selective","deferred","profile_full","profile_deferred"])
    p.add_argument("repeat",type=int,choices=[1,2]);p.add_argument("attempt",type=int)
    a=p.parse_args()
    blocked=gate()
    if blocked:
        print("Formal training holds priority:",blocked,flush=True)
        return 76
    from experiments.ccs_slim_v2.training.vram_probe import Guard
    from experiments.lowtex_pro5000_hr_aug.training.runtime import is_memory_failure
    directory=arm_dir(a.model,a.side,a.variant,a.repeat)/f"attempt_{a.attempt:02d}"
    directory.mkdir(parents=True,exist_ok=False)
    guard=None
    try:
        guard=Guard(44,directory/"memory.json")
        result=run(a,directory,guard)
    except Exception as exc:
        result=dict(status="RESOURCE_PRESSURE" if is_memory_failure(exc) else "ERROR",
                    error=str(exc),trace=traceback.format_exc(),memory=getattr(guard,"last",{}),time=now())
    finally:
        if guard is not None:
            guard.close()
    write(directory/"result.json",result)
    print(result["status"],result.get("error",""),flush=True)
    return {"PASS":0,"RESOURCE_PRESSURE":75,"ERROR":1}[result["status"]]


if __name__=="__main__":
    sys.exit(main())
