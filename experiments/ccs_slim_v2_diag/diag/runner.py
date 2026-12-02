"""One inference-only run, with independent diagnostics surviving a failed module."""
import copy
import fcntl
import gc
import json
import os
from datetime import datetime,timezone
from pathlib import Path
import time
import traceback
import numpy as np
import torch
from . import native
from .audit_false_positives import oracle_pair,oracle_summary,summarize
from .bench import benchmark,gpu_state
from .context import build,runtime_dir
from .eval_external_baselines import evaluate as external,MODELS
from .profile_latency import STAGES,NATIVE,increments
from .protocol import HERE,DOMAINS,V1,pair_key,digest,receipt,verified,read,write
from .report import render,delta
from .scan_engine import audited_default,baseline_status,stage_store,scan,truncated,progress
from .sweep_k_thr import Config,thresholds,pick_b,pick_c,pick,pareto,rank


class Experiment:
    def __init__(self,ctx):
        self.c=ctx;self.models={};self.scans={};self.refs={};self.errors={}
        self.clean={};self.profiles={}
        self.start=time.monotonic();self.default=None
        self.results=dict(history={k:dict(v) for k,v in ctx.history.items()})
        for r in self.results["history"].values():
            for k in ("md_auc10","tp_auc10","median_ms"):
                if r.get(k):r[k]=float(r[k])
        self.state="RUNNING"

    def model(self,name):
        if name not in self.models:
            self.models.clear();gc.collect();torch.cuda.empty_cache()
            self.models[name]=native.load_model(self.c,name)
        return self.models[name]

    def save(self,stage):
        ctx=self.c
        write(ctx.out/"results.json",self.results)
        write(ctx.out/"status.json",dict(status=self.state,stage=stage,mode=ctx.mode,updated=datetime.now(timezone.utc).isoformat(),
              identity=ctx.identity,errors=self.errors,elapsed_s=time.monotonic()-self.start,inputs="development",sealed=ctx.protocol["sealed"]))
        render(ctx.out)

    def module(self,label,fn):
        self.save(label);print(f"Stage {label}",flush=True)
        try:
            return fn()
        except Exception as exc:
            self.errors[label]=f"{type(exc).__name__}: {exc}"
            write(self.c.out/"errors"/(label+".json"),dict(error=self.errors[label],trace=traceback.format_exc()))
            print(label,self.errors[label],flush=True);self.models.clear();gc.collect();torch.cuda.empty_cache()
            return None
        finally:self.save(label)

    def register(self,c,stage):
        self.refs.setdefault(c,set()).add(stage)

    def update_scan(self,items):
        self.scans.update(items)
        for c,r in self.scans.items():
            r["stages"]=sorted(self.refs.get(c,set()));r["comparable"]=self.results.get("baseline")=="PASS"
        self.results["sweep_k_thr"]=list(self.scans.values())
        for c,r in items.items():
            print(f"{c.key} TP@10={r.get('tp_auc10')} MD@10={r.get('md_auc10')} failed MD/TP={r.get('md_failures')}/{r.get('tp_failures')} forwards={r.get('forward_count')} cache={r.get('cache_hits')}",flush=True)
        self.save("sweep")

    def measure(self,name,c,instrumented=False):
        # Solver-side truncation leaves the normal matcher forward identical.
        raw=Config(c.k,c.thr,None,c.residual)
        key=(name,raw)
        if key not in self.clean:
            self.clean[key]=benchmark(self.c,self.model(name),name,raw)[0]
        if instrumented and key not in self.profiles:
            self.profiles[key]=benchmark(self.c,self.model(name),name,raw,True)
        return self.clean[key]

    def timing(self,c):
        row=self.measure("p4_v2",c)
        self.scans[c].update({k:row[k] for k in ("median_ms","p95_ms","infer_reserved_gib")})

    def baseline(self):
        ctx=self.c;model=self.model("p4_v2");t=float(model.core.coarse_match_thres);self.default=t
        c=Config(16,t);self.register(c,"A")
        if model.cfg["router_topk"]!=16 or model.core.refine_iters!=2 or model.graph is None:
            raise RuntimeError("default P4 is not K16 / LHG / RRU-2")
        write(ctx.out/"effective_settings.json",dict(default=c.record(),operator="logp > max(logp) + log(thr), MNN, cap",thresholds=thresholds(t),
             unique_thresholds=len({x["effective"] for x in thresholds(t)}),position="after LHG and full sparse normalization, before fine correlation",
             final_score="native fine row softmax x column softmax, FP32 on selected (m,i,j), stable descending index",
             reference="original CCSMatcher.forward and v2 matched_original/pair_metrics; no training",rru=model.core.refine_iters))
        eq=audited_default(ctx,model,c)
        entire=scan(ctx,model,"p4_v2",[c],t)
        base=baseline_status(ctx,entire[c],stage_store(ctx,"p4_v2",c),c,eq)
        self.results.update(baseline=base["status"],historical_reproduction=base["historical_status"]);self.update_scan(entire)

    def sweep(self):
        ctx=self.c;t=self.default
        if t is None:raise ValueError("default model unavailable")
        model=self.model("p4_v2")
        base=Config(16,t)
        if base not in self.scans:raise ValueError("default row unavailable")
        ref=self.scans[base]["md_auc10"]
        ks=(8,16) if ctx.mode=="smoke" else (6,8,10,12,16)
        for k in ks:
            c=Config(k,t);self.register(c,"A")
            if c not in self.scans:self.update_scan(scan(ctx,model,"p4_v2",[c],t))
        # Unresolved comparability can still exercise the matrix. Those rows never enter public selection.
        def branch_rows():
            return [dict(r,comparable=True) for r in self.scans.values()]
        second=pick_b(branch_rows(),ref)
        chosen=[16]+([second["k"]] if second else [])
        selection=self.results.setdefault("selection",{})
        selection.update(b_ks=chosen,b_reason="MD constraint then TP, MD, smaller K" if second and second["md_auc10"]>=ref-.5 else "smallest MD drop; diagnostic only")
        factors=thresholds(t)
        if ctx.mode=="smoke":factors=[factors[0],factors[1]]
        for k in chosen:
            group=[]
            for entry in factors:
                c=Config(k,entry["effective"]);self.register(c,"B");group.append(c)
            self.update_scan(scan(ctx,model,"p4_v2",group,t))
        candidates=branch_rows()
        selected=pick_c(candidates,ref)
        if selected:
            tied=[r for r in candidates if r["complete"] and r["tp_auc10"]==selected["tp_auc10"] and r["md_auc10"]==selected["md_auc10"]]
            if len(tied)>1:
                for r in tied:self.timing(Config(r["k"],r["thr"]))
            selected=pick_c(branch_rows(),ref)
            parent=Config(selected["k"],selected["thr"]);group=[Config(parent.k,parent.thr,n) for n in (None,1000,500)]
            for c in group:self.register(c,"C")
            self.update_scan(truncated(ctx,model,parent,group))
        for k in (8,16):
            for residual in (1,0):
                c=Config(k,t,None,residual);self.register(c,"LHG")
                if c not in self.scans:self.update_scan(scan(ctx,model,"p4_v2",[c],t))
        self.update_scan({})
        for c in self.scans:self.timing(c)
        self.results["ablation"]={}
        for k in (8,16):
            pos=self.scans[Config(k,t)];zero=self.scans[Config(k,t,None,0)]
            if pos["complete"] and zero["complete"] and self.results.get("baseline")=="PASS":
                self.results["ablation"][k]={key:delta(pos.get(key),zero.get(key)) for key in ("md_auc10","tp_auc10")}

    def profile(self):
        ctx=self.c;t=self.default
        if t is None:t=float(self.model("p4_v2").core.coarse_match_thres)
        series=[("P1",16),("p3_v2",16),("p4_v2",16),("p4_v2",8),("p4_v2",12)]
        for name,k in series:
            if not ctx.ck_sha[name]:
                self.errors["timing_"+name]="checkpoint missing";continue
            try:
                m=self.model(name)
                c=Config(k,t if m.router is not None else float(m.core.coarse_match_thres))
                self.measure(name,c,True)
            except Exception as e:
                self.errors[f"profile_{name}_{k}"]=str(e)
                write(ctx.out/"errors"/f"profile_{name}_{k}.json",dict(trace=traceback.format_exc()))
        self.results["latency_profile"]=[];attribution={};self.results["attribution"]=attribution
        for (name,c),(result,samples) in self.profiles.items():
            clean=self.clean[name,c];label=f"{name}_K{c.k}" if name!="P1" else name
            peers={other:next((v[1] for (n,cf),v in self.profiles.items() if n==other and cf.k==16),[]) for other in ("P1","p3_v2")}
            changes={other:increments(samples,peer) for other,peer in peers.items()}
            for s in ("clean_total",*STAGES,NATIVE):
                r=result["segments"].get(s,{})
                self.results["latency_profile"].append(dict(label=label,model=name,stage=s,
                    median_ms=clean["median_ms"] if s=="clean_total" else r.get("median"),
                    p95_ms=clean["p95_ms"] if s=="clean_total" else r.get("p95"),mean_ms=clean["mean_ms"] if s=="clean_total" else r.get("mean"),
                    share_pct=r.get("share_pct"),infer_reserved_gib=clean["infer_reserved_gib"],avg_raw_edges=result["avg_raw_edges"],
                    avg_unique_edges=result["avg_unique_edges"],**{f"delta_{'p1' if other=='P1' else 'p3'}_{key}":changes[other].get(s,{}).get(key) for other in peers for key in ("ms","pct")}))
            if name=="p4_v2":
                largest=max(STAGES,key=lambda s:result["segments"][s]["mean"])
                attribution[label+" 最大平均耗时"]=f"{largest} {result['segments'][largest]['mean']:.3f} ms"
                for other,ch in changes.items():
                    valid={s:v for s,v in ch.items() if v["ms"] is not None}
                    if valid:
                        s=max(valid,key=lambda s:valid[s]["ms"])
                        attribution[label+" 相对 "+other+" 最大增量"]=f"{s} {valid[s]['ms']:+.3f} ms"
        self.select()

    def select(self):
        ctx=self.c
        if self.default is None or Config(16,self.default) not in self.scans:return
        base=self.scans[Config(16,self.default)]
        if base.get("md_auc10") is None:return
        measured=next((v for (n,_),v in self.clean.items() if n=="P1"),None)
        p1=None if not measured else measured["median_ms"]
        limit=1.10*p1 if p1 is not None else None
        rows=list(self.scans.values());best=pick(rows,base["md_auc10"]);deployed=pick(rows,base["md_auc10"],limit) if limit is not None else None
        front=pareto(rows)
        hist=dict(self.results["history"].get("P3_v1",{}))
        p=ctx.v1out/"P3"/V1/"R1216/selected/texturepoor.json"
        if p.is_file():hist["tp_1012_auc10"]=read(p).get("per_scene",{}).get("1012",{}).get("auc@10")
        historic_ok=self.results.get("historical_reproduction")=="REPRODUCED"
        current_v1=self.results.get("current_p3_v1",{})
        v1_reference=hist if historic_ok else current_v1 if current_v1.get("complete") else {}
        diffs={}
        for role,r in (("精度候选",best),("精度及延迟候选",deployed)):
            if r:
                for label,ref in (("默认 P4",base),("历史 P3_v1" if historic_ok else "同机复测 P3_v1",v1_reference)):
                    # A smoke subset is not comparable to full historical development AUC.
                    if label!="默认 P4" and (ctx.mode!="full" or not ref):continue
                    diffs[role+" 相对 "+label]={k:delta(r.get(k),ref.get(k)) for k in ("md_auc10","tp_auc10","tp_1012_auc10","tp_epi_consist","median_ms")}
                if ctx.mode=="full":diffs[role+" 相对历史 P2"]={"md_auc10":delta(r.get("md_auc10"),self.results["history"]["P2"].get("md_auc10"))}
        for r in rows:r.update(pareto=r["key"] in front,selected_accuracy=bool(best and r["key"]==best["key"]),selected_latency=bool(deployed and r["key"]==deployed["key"]))
        self.results.setdefault("selection",{}).update(accuracy=best["key"] if best else None,deployment=deployed["key"] if deployed else None,
               budget_ms=limit,budget_source="P1 current same cohort" if measured else "unknown",differences=diffs)
        if ctx.mode=="full":
            if not deployed:
                advice="同口径延迟资格未知，暂缓替代 P3_v1。" if limit is None else "没有同时满足 MD 与 P1 延迟预算的候选，当前开发集结果不支持替代 P3_v1。"
            elif not v1_reference:
                advice="历史默认行存在差异，当前尚无完整的同机 P3_v1 复测，替代资格待定。"
            else:
                tp=delta(deployed["tp_auc10"],v1_reference.get("tp_auc10"));md=delta(deployed["md_auc10"],v1_reference.get("md_auc10"));ms=delta(deployed["median_ms"],v1_reference.get("median_ms"))
                advice=f"部署候选相对 P3_v1 的 TP@10 {tp:+.3f} 分、MD@10 {md:+.3f} 分、matcher {ms:+.3f} ms。"
                advice+=("三个指标均持平或改善，开发集支持替代。" if tp>=0 and md>=0 and ms<=0 else "存在指标取舍，开发集未显示全面替代优势。")
            self.results["selection"]["replacement"]=advice
        base_scene=ctx.out/"scenes/p4_v2"/(Config(16,self.default).key+".json")
        if base_scene.is_file():
            from .protocol import csvfile
            base_values=read(base_scene); scene_rows=[]
            for config in self.scans:
                f=base_scene.parent/(config.key+".json")
                if f.is_file():
                    for domain,cells in read(f).items():
                        for scene,values in cells.items():
                            ref=base_values.get(domain,{}).get(scene,{})
                            scene_rows.append(dict(config=config.key,domain=domain,scene=scene,pairs=values["pairs"],failed=values["failed"],
                                  auc10=values["auc@10"],delta_default_auc10=delta(values["auc@10"],ref.get("auc@10"))))
            csvfile(ctx.out/"scene_differences.csv",scene_rows)
        self.results["sweep_k_thr"]=rows

    def contemporary_references(self):
        ctx=self.c
        if ctx.mode!="full" or self.results.get("historical_reproduction")!="OUTPUT_DIFFERENCES":return
        if not ctx.ck_sha.get("P3"):
            self.errors["current_p3_v1"]="historical checkpoint unavailable";return
        model=self.model("P3")
        # v1 historical presets and the selected job are read from that run itself.
        ck=torch.load(ctx.checkpoints["P3"],map_location="cpu",weights_only=False)
        cfg=ck.get("config",{})
        for name in ("router_topk","refine_iters"):
            if name in cfg and cfg[name]!=model.cfg[name]:raise ValueError("v1 preset differs from selected "+name)
        c=Config(int(model.cfg["router_topk"]),float(model.core.coarse_match_thres))
        r=scan(ctx,model,"P3",[c],c.thr)[c]
        timing=self.measure("P3",c)
        r.update(median_ms=timing["median_ms"],p95_ms=timing["p95_ms"],source="current full rerun of selected P3_v1")
        self.results["current_p3_v1"]=r
        self.select()

    def fp(self):
        ctx=self.c
        t=float(self.model("p4_v2").core.coarse_match_thres)
        fps=[];oracles=[]
        for name,c in (("p4_v2",Config(16,t)),("p4_v2",Config(8,t)),("P2",Config(16,t))):
            if not ctx.ck_sha[name]:
                self.errors["fp_"+name]="checkpoint missing";continue
            model=self.model(name)
            if name=="P2":c=Config(16,float(model.core.coarse_match_thres))
            store=stage_store(ctx,name,c)
            scan(ctx,model,name,[c],t,("md",))
            obs=[];rows=[]
            for ix,r in enumerate(ctx.cohorts["md"]):
                saved=store.get("md",r)
                if not saved:continue
                arr=store.arrays("md",r)
                geo={level:{k:arr[level+"_"+k] for k in ("category","confidence","reason","band")} for level in ("fine","coarse")}
                obs.append(geo)
                model_label=name if name=="P2" else f"{name}_K{c.k}"
                path=ctx.out/"oracle_pairs"/model_label/(digest(pair_key(r))+".json")
                identity=digest([ctx.identity,c.key,name,saved["blob"],"seeds0-4"])
                if verified(path,identity):part=read(path)["payload"]
                else:
                    part=oracle_pair(native.restore_meta(saved["meta"]),arr["p"],arr["q"],geo["fine"]["category"])
                    if part[0]["pose_error"]!=saved["row"]["pose_error"]:
                        raise ValueError("original oracle input did not reproduce saved pose")
                    receipt(path,identity,part)
                rows+=part
            if obs:
                fps.extend(dict(model=model_label,**r) for r in summarize(obs))
                oracles.extend(dict(model=model_label,**r) for r in oracle_summary(rows,list(map(pair_key,ctx.cohorts["md"]))))
            self.results.update(fp_audit=fps,dustbin_pose_oracle=oracles)
            self.save("fp_"+name)

    def externals(self):
        self.models.clear();gc.collect();torch.cuda.empty_cache()
        rows=[]
        for key in MODELS:
            try:r=external(self.c,key)
            except Exception as e:r=dict(method=MODELS[key][0],status="ERROR",reason=str(e),completed=0,expected=len(self.c.cohorts["tp"]))
            default=self.scans.get(Config(16,self.default),{})
            selected=next((q for q in self.scans.values() if q.get("selected_accuracy")),{})
            if r["status"]=="OK" and self.results.get("baseline")=="PASS":
                for label,ref in (("default",default),("selected",selected)):
                    r["delta_"+label+"_tp10"]=delta(r.get("tp_auc10"),ref.get("tp_auc10"))
            if r["status"]=="ERROR":self.errors["external_"+key]=r["reason"]
            rows.append(r)
            self.results["external_baselines"]=rows;self.save("external_"+key)


def execute(args):
    ctx=build(args);ctx.out=runtime_dir(ctx,args.resume)
    print("Diagnostic run",ctx.out,"identity",ctx.identity,flush=True)
    with (ctx.out/"run.lock").open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        app=Experiment(ctx)
        write(ctx.out/"environment.json",dict(initial=gpu_state(),launcher_log=os.environ.get("DIAG_LAUNCH_LOG"),pid=os.getpid()))
        print("GPU",gpu_state(),flush=True)
        for label,fn in (("default_reproduction",app.baseline),("sweep",app.sweep),("profile",app.profile),("contemporary_references",app.contemporary_references),("fp_oracle",app.fp),("external",app.externals)):
            app.module(label,fn)
        app.select()
        if app.results.get("baseline")!="PASS":app.errors["baseline"]="unresolved default reproduction"
        if any(not row["complete"] for row in app.scans.values()):app.errors["coverage"]="incomplete configuration"
        external_missing=any(x.get("status")!="OK" for x in app.results.get("external_baselines",[]))
        app.state="PARTIAL" if app.errors else "COMPLETE_WITH_EXTERNAL_SKIPS" if external_missing else "COMPLETE"
        app.save("finished");print(app.state,ctx.out/"DIAGNOSIS_REPORT.md",flush=True)
        return 1 if app.errors else 0
