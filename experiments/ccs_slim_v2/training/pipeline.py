"""Each operation is bound to scientific inputs, selected weights and verified outputs."""
import datetime as dt
import fcntl
import signal
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

from ..common import (BUDGET, DEV, EXP, OLD, append, artifact_receipt, code_identity, config, digest,
                      intact, lock, maybe, now, read, safe_run_id, sha, verify_protocol, write)
from .options import options
from .sealed import DOMAINS, permission


def scientific(a):
    from .evidence import baseline_identity
    protocol=verify_protocol()
    calibrations={}
    for line in (EXP/"audit/calibration.sha256").read_text().splitlines():
        val,name=line.split()
        calibrations[name]=val
        if sha(EXP/name)!=val:
            raise ValueError(f"frozen calibration changed: {name}")
    return dict(mode=a.mode,models=a.models,budget=BUDGET[a.mode],protocol=protocol,calibrations=calibrations,
                official_expected_sha=(EXP/"audit/official.sha256").read_text().split()[0],
                configs={n:config(n,a.router_topk,a.lhg_max_delta) for n in a.models},
                code=code_identity(a.repo_root),manifest_sha=sha(OLD/"manifests/hashes.json"),
                texture_sha=sha(EXP/"calibration/texture_R1216.json"),solver_sha=sha(a.repo_root/"utils/metrics.py"),
                weights=str(a.weights),weights_sha=sha(a.weights) if a.weights.is_file() else None,
                baseline_report=str(a.baseline_report),baseline_sha=baseline_identity(a.baseline_report),data_root=str(a.data_root),texturepoor_root=str(a.texturepoor_root))


def resolve_id(a,fingerprint,reports):
    if a.run_id:
        return safe_run_id(a.run_id)
    if a.resume_pipeline:
        candidates=sorted((reports/a.mode).glob("*/run.json"),key=lambda p:p.stat().st_mtime_ns,reverse=True)
        for path in candidates:
            s=read(path)
            if s.get("mode")==a.mode and s.get("identity")==fingerprint:
                return safe_run_id(s["run_id"])
        raise ValueError("no same-mode run with matching scientific fingerprint to resume")
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid.uuid4().hex[:8]


def validate_resume(old,identity,resume):
    if old and not resume:
        raise FileExistsError("existing run ID requires --resume-pipeline")
    if resume and (not old or old.get("identity")!=identity):
        raise ValueError("missing run or mismatching scientific fingerprint")


class Pipeline:
    def __init__(self,a,spec):
        self.a=a
        self.spec=spec
        self.identity=digest(spec)
        self.report=EXP/"reports"/a.mode/a.run_id
        self.output=EXP/"outputs"/a.mode/a.run_id
        self.cache=EXP/"outputs/shared"/digest([spec["manifest_sha"],str(a.data_root)])[:24]
        a.report=self.report
        self.opts={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}

    def persist(self):
        self.state["updated"]=now()
        write(self.report/"run.json",self.state)
        index=EXP/"reports"/f"progress_{self.a.mode}.json"
        with lock(index.with_suffix(".lock")):
            latest=maybe(index)
            if latest.get("invocation","") <= self.state["invocation"]:
                write(index,dict(run_id=self.a.run_id,mode=self.a.mode,report=str(self.report),
                                 identity=self.identity,status=self.state["status"],updated=self.state["updated"],
                                 invocation=self.state["invocation"]))

    def stage(self,name,signature,work):
        key=digest([self.identity,name,signature])
        record=self.state["stages"].get(name,{})
        if intact(self.output,record,key):
            return
        self.state["active"]=name
        self.persist()
        begin=time.monotonic()
        try:
            paths=list(work())
            receipt=artifact_receipt(self.output,paths,key)
        finally:
            model=name.split("/")[0]
            tm=self.state["timings"].setdefault(model,dict(train_s=0.,wall_s=0.))
            elapsed=time.monotonic()-begin
            tm["wall_s"]+=elapsed
            if name.endswith("/train"):
                tm["train_s"]+=elapsed
            self.persist()
        self.state["stages"][name]=receipt
        self.persist()

    def job(self,name,side,**extra):
        return dict(options=self.opts,model=name,cfg=self.spec["configs"].get(name,{}),side=side,
                    identity=self.identity,report=str(self.report),cache=str(self.cache),**extra)

    def child(self,job,directory):
        from .vram_probe import child
        code=child(job,directory)
        if code:
            raise subprocess.CalledProcessError(code,[job["action"],str(directory)])
        return read(directory/"result.json")

    def profile(self,name,side,forced=None):
        from .vram_probe import probe
        suffix="probe" if forced is None else "probe_"+forced
        directory=self.output/name/f"R{side}"/suffix
        base=self.job(name,side,formal=True)
        if forced:
            base.update(requested_precision=forced,precision_reason="matched paired route-control precision")
        def measure():
            probe(base,directory)
            return [directory/"selected.json",*directory.glob("trials_*.json"),*directory.glob("*/result.json")]
        key=f"{name}/R{side}/{suffix}"
        self.stage(key,[self.a.gpu,self.a.vram_cap_gib],measure)
        return key,read(directory/"selected.json")

    def prepare_pair(self):
        self.paired_overrides={}
        pair=("p3_route_ctrl","p3_v2")
        if not set(pair)<=set(self.a.models):
            return
        for side in (1024,1216):
            chosen={n:self.profile(n,side)[1]["selected"]["precision"] for n in pair}
            if len(set(chosen.values()))>1:
                for n in pair:
                    if chosen[n]!="float16":
                        self.profile(n,side,"float16")
                        self.paired_overrides[n,side]="float16"
                chosen=dict.fromkeys(pair,"float16")
            write(self.report/f"paired_precision_R{side}.json",chosen)

    def train(self,name,side,start,end,previous):
        stage=self.output/name/f"R{side}"
        base=self.job(name,side,formal=True)
        probe_name,selected=self.profile(name,side,self.paired_overrides.get((name,side)))
        def run():
            formal_name = f"{name}/R{side}/train"
            if self.state["stages"].get(formal_name):
                # A previously completed stage failed its receipt. Preserve every old
                # artifact, then rebuild from the preceding verified fixed-step state.
                archive = self.output/"repairs"/name/f"R{side}"/uuid.uuid4().hex
                archive.mkdir(parents=True)
                for path in stage.iterdir():
                    if not path.name.startswith("probe"):
                        path.rename(archive/path.name)
                self.state["stages"].pop(formal_name)
                self.persist()
            best=selected["selected"]
            choices=[best]+sorted((r for r in selected["choices"] if r["micro"]<best["micro"]),
                                  key=lambda r:-r["micro"])
            for profile in choices:
                job=dict(base,action="train",start=start,end=end,total=sum(BUDGET[self.a.mode]),previous=str(previous) if previous else None,
                         micro=profile["micro"],precision=profile["precision"],checkpointing=profile["checkpointing"])
                try:
                    self.child(job,stage)
                    break
                except subprocess.CalledProcessError as exc:
                    if exc.returncode!=75:
                        raise
                    append(self.report/"recovery.jsonl",dict(model=name,side=side,micro=profile["micro"],
                           reason=maybe(stage/"result.json").get("error"),time=now()))
            else:
                self.state["stages"].pop(probe_name,None)
                self.persist()
                raise subprocess.CalledProcessError(75,["no safe training profile",str(stage)])
            files=[stage/f for f in ("checkpoint_last.ckpt","checkpoint_best.ckpt","training_summary.json","training.jsonl")]
            for folder in ("before","after","selected","nominated_full_dev"):
                files.extend(p for p in (stage/folder).rglob("*") if p.is_file())
            return files
        stage_name=f"{name}/R{side}/train"
        missing=self.state.setdefault("missing",{})
        if stage_name in missing:
            self.state["stages"].pop(stage_name,None)
        self.stage(stage_name,[start,end,sha(previous) if previous else None],run)
        development=read(stage/"training_summary.json").get("development_status",{})
        if any(development.get(domain)!="PASS" for domain in DEV):
            missing[stage_name]=dict(development=development)
        else:
            missing.pop(stage_name,None)
        return stage/"checkpoint_last.ckpt",stage/"checkpoint_best.ckpt"

    def inference(self,name,side,action,directory,checkpoint=None,domain=None,old=None):
        base=self.job(name,side,action=action,domain=domain)
        signature=sha(checkpoint) if checkpoint else self.spec["weights_sha"]
        if checkpoint:
            base.update(checkpoint=str(checkpoint),checkpoint_sha=signature)
        if old:
            base.update(old)
        def run():
            result=self.child(base,directory)
            missing=self.state.setdefault("missing",{})
            if result.get("status")=="BLOCKED":
                missing[str(directory)+"/"+str(domain)]=result.get("reason")
            else:
                missing.pop(str(directory)+"/"+str(domain),None)
            if action=="benchmark":
                return [directory/"benchmark.json",directory/"samples.json"]
            files=[directory/(domain+".json")]
            if result.get("status")=="PASS":
                files.append(directory/(domain+"_pairs.jsonl"))
                if action=="replay":
                    files.extend((directory/"grids").glob("*.npz"))
            return files
        name_key=str(directory.relative_to(self.output))+"/"+(domain or action)
        # A data-blocked operation has no permanent completion receipt.
        existing=directory/((domain+".json") if domain else "benchmark.json")
        if maybe(existing).get("status")=="BLOCKED":
            self.state["stages"].pop(name_key,None)
        self.stage(name_key,[signature,action,base["cfg"]],run)

    def execute(self):
        import torch
        from .data import prepare
        from .evidence import historical_config
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable for real pipeline; CPU acceptance uses tests/")
        if not self.spec["weights_sha"]:
            raise FileNotFoundError(self.a.weights)
        if self.spec["weights_sha"] != (EXP/"audit/official.sha256").read_text().split()[0]:
            raise ValueError("weights do not match the frozen official MegaDepth checkpoint")
        if any(n!="p0" for n in self.a.models):
            prepare(self.a.data_root,self.cache)
        for side in (1024,1216):
            f=f"texture_R{side}.json"
            (self.report/"calibration").mkdir(exist_ok=True)
            shutil.copyfile(EXP/"calibration"/f,self.report/"calibration"/f)
        self.prepare_pair()
        for name in self.a.models:
            last=best=None
            start=0
            for side,count in zip((1024,1216),BUDGET[self.a.mode]):
                if name=="p0":
                    for domain in DEV:
                        self.inference(name,side,"eval",self.output/name/f"R{side}/after",domain=domain)
                else:
                    last,best=self.train(name,side,start,start+count,last)
                start+=count
                self.inference(name,side,"benchmark",self.output/name/"efficiency"/f"R{side}",best)
            selected=maybe(self.report/"selection.json")
            ck=best or self.a.weights
            selected[name]=dict(path=str(ck),sha256=sha(ck),identity=self.identity)
            write(self.report/"selection.json",selected)
            from .summarize_results import summarize
            summarize(self.report)
        if "p3_v2" in self.a.models:
            old=historical_config(self.a.baseline_report)
            if old:
                from experiments.lowtex_pro5000_hr_aug.utils.run_io import config as original
                ck,_,identity=old
                for k in (8,16):
                    cfg=dict(original("P3"),router_topk=k,refine_iters=4)
                    self.inference("p3_v2",1216,"replay",self.output/"historical_replay"/f"K{k}",ck,"megadepth",
                                   dict(cfg=cfg,checkpoint_identity=identity))
            else:
                self.state.setdefault("missing",{})["historical_replay"]="old P3 selected checkpoint or verified identity unavailable"

    def sealed(self,gate):
        a=self.a
        selected=maybe(self.report/"selection.json").get("p4_v2",{})
        from .sealed import development_proof
        proof=None
        same_budget=False
        if a.eval_sealed_test and a.mode in ("medium","full") and gate["overall"]=="GO":
            from .summarize_results import collect
            from .evidence import expected
            proof=development_proof(self.state)
            comparison=collect(self.report,self.state,expected())
            expected_visits=16*sum(BUDGET[a.mode])
            same_budget=all(comparison[n][0].get("budget_verified") and comparison[n][0]["budget"]==expected_visits
                            for n in ("P3_v1","P1","P3_v2","P4_v2"))
        full=bool(proof)
        reason=permission(a.mode,a.eval_sealed_test,gate["overall"],full,bool(selected),same_budget)
        if reason:
            path=self.report/"sealed_status.json"
            previous=maybe(path)
            if not any(v.get("status")=="PASS" for v in previous.values()):
                write(path,{d:dict(status="NOT_RUN",reason=reason) for d in DOMAINS})
            return
        ck=Path(selected["path"])
        write(self.report/"sealed_freeze.json",dict(identity=self.identity,code=self.spec["code"],protocol=self.spec["protocol"],
              manifest=self.spec["manifest_sha"],solver=self.spec["solver_sha"],config=digest(self.spec["configs"]["p4_v2"]),
              checkpoint=sha(ck),full_dev=full,development=proof,same_budget=same_budget,gate=sha(self.report/"gate_receipt.json")))
        statuses=maybe(self.report/"sealed_status.json")
        from .summarize_results import csvfile
        formal_rows=[]
        for domain in DOMAINS:
            d=self.output/"p4_v2/sealed"
            self.inference("p4_v2",1216,"sealed",d,ck,domain)
            result=read(d/(domain+".json"))
            statuses[domain]=dict(status=result["status"],reason=result.get("reason"),artifact=str(d/(domain+".json")))
            write(self.report/"sealed_status.json",statuses)
            for aggregation in ("global_metrics","scene_equal"):
                row=dict(model="P4_v2",domain=domain,split="sealed_test",aggregation=aggregation,
                         status=result["status"],resolution=1216,precision="float16",checkpoint_sha=selected["sha256"])
                row.update({k:result.get(aggregation,{}).get(k) for k in ("auc@5","auc@10","auc@20","coverage0","coverage1")})
                formal_rows.append(row)
            csvfile(self.report/"sealed_results.csv",formal_rows)

    def run(self):
        from .summarize_results import summarize
        old=maybe(self.report/"run.json")
        validate_resume(old,self.identity,self.a.resume_pipeline)
        self.state=old or dict(identity=self.identity,science=self.spec,models=self.a.models,run_id=self.a.run_id,
                               mode=self.a.mode,output=str(self.output),stages={},timings={})
        self.state.update(status="RUNNING",error=None,invocation=now())
        append(self.report/"invocations.jsonl",dict(time=self.state["invocation"],runtime=self.opts))
        self.output.mkdir(parents=True,exist_ok=True)
        self.persist()
        if not (self.report/"sealed_status.json").is_file():
            write(self.report/"sealed_status.json",{d:dict(status="NOT_RUN",reason="awaiting qualified development")
                                                    for d in DOMAINS})
        try:
            summarize(self.report)
            self.execute()
            gate=summarize(self.report)
            self.sealed(gate)
            self.state["status"]="COMPLETE_WITH_GAPS" if self.state.get("missing") else "COMPLETE"
        except BaseException as exc:
            self.state.update(status="PAUSED_RESOURCE" if getattr(exc,"returncode",None)==75 else "INCOMPLETE",error=str(exc))
            raise
        finally:
            self.persist()
            if not (self.report/"sealed_status.json").is_file():
                write(self.report/"sealed_status.json",{d:dict(status="NOT_RUN",reason="development or gate incomplete") for d in DOMAINS})
            summarize(self.report)


def main(argv=None):
    a=options(argv)
    if a.dry_run:
        print(f"DRY RUN {a.mode} {','.join(a.models)} updates/model={BUDGET[a.mode]} effective batch=16; no run created")
        return 0
    spec=scientific(a)
    a.run_id=resolve_id(a,digest(spec),EXP/"reports")
    if a.print_run_id:
        print(a.run_id)
        return 0
    os.environ["CUDA_VISIBLE_DEVICES"]=a.gpu
    pipe=Pipeline(a,spec)
    pipe.report.mkdir(parents=True,exist_ok=True)
    def stop(signum,frame):
        raise SystemExit(128+signum)
    previous=signal.signal(signal.SIGTERM,stop)
    try:
        with (pipe.report/"run.lock").open("a") as lease:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            # A live worker holds the same open file description if the controller dies.
            os.environ["CCS_V2_RUN_FD"]=str(lease.fileno())
            try:
                pipe.run()
            finally:
                os.environ.pop("CCS_V2_RUN_FD",None)
    finally:
        signal.signal(signal.SIGTERM,previous)
    return 0


if __name__=="__main__":
    try:
        sys.exit(main())
    except subprocess.CalledProcessError as exc:
        print(exc,file=sys.stderr)
        sys.exit(exc.returncode if exc.returncode>0 else 128-exc.returncode)
