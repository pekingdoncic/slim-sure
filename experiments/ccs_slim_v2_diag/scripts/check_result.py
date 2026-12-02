"""Read-only independent verification of a finished run. Write a separate verification receipt."""
import argparse
import csv
import json
import math
from pathlib import Path
from collections import defaultdict
from experiments.ccs_slim_v2_diag.diag.metrics import aggregate
from experiments.ccs_slim_v2_diag.diag.protocol import HERE,read,write,digest,sha,pair_key
from experiments.ccs_slim_v2_diag.diag.profile_latency import STAGES
from experiments.ccs_slim_v2_diag.diag.audit_false_positives import oracle_summary


def same(a,b):
    if a is None or b is None:return a is b
    return math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-10)


def check(path):
    d=path.resolve()
    if (HERE/"reports").resolve() not in d.parents:
        raise ValueError("expected a run inside the diagnostics reports directory")
    results=read(d/"results.json");status=read(d/"status.json");mode=status["mode"]
    cohort=read(d/"cohort.json");expected={k:list(map(pair_key,v)) for k,v in cohort.items()}
    errors=[]
    def require(ok,msg):
        if not ok:errors.append(msg)
    require(status["status"] in ("COMPLETE","COMPLETE_WITH_EXTERNAL_SKIPS","PARTIAL"),"run is still active")
    require([len(expected[k]) for k in ("md","tp")]==([2,6] if mode=="smoke" else [256,300]),"cohort count")
    ident=read(d/"identity.json")["identity"]
    table=results.get("sweep_k_thr",[]);total=0
    for config in table:
        key=config["key"];folder=d/"pairs/p4_v2"/key
        spec={k:config[k] for k in ("k","thr","top_n","residual","key")}
        identity=digest([ident,"p4_v2",spec])
        for domain,keys in expected.items():
            raw=[]
            for f in sorted((folder/domain).glob("*.json")):
                if f.name.endswith(".error.json"):continue
                r=read(f);p=r["payload"]
                require(r["identity"]==identity and r["digest"]==digest(p),f"pair receipt {f}")
                if p["blob"]:
                    require(sha(f.with_suffix(".npz"))==p["blob"],f"match blob {f}")
                raw.append(p["row"])
            out,_=aggregate(raw,keys,domain)
            require(out["complete"],f"{key}/{domain} incomplete")
            for name in (f"{domain}_auc5",f"{domain}_auc10",f"{domain}_auc20",f"{domain}_pooled_auc10"):
                require(same(out.get(name),config.get(name)),f"{key}/{name} disagrees")
            total+=len(raw)
    oracle_rows=results.get("dustbin_pose_oracle",[]);oracle_pairs=0
    for folder in (d/"oracle_pairs").glob("*"):
        raw=[]
        for f in folder.glob("*.json"):
            p=read(f);z=p["payload"]
            require(p["digest"]==digest(z) and len(z)==7,f"oracle receipt {f}")
            a,b,*c=z
            require(a["removed"]==0 and set(v["seed"] for v in c)==set(range(5))
                    and all(v["removed"]==b["removed"] for v in c),f"pair-level random deletion {f}")
            raw+=z;oracle_pairs+=1
        summary=oracle_summary(raw,expected["md"])
        for q in summary:
            actual=next((r for r in oracle_rows if (r["model"],r["arm"],r["seed"])==(folder.name,q["arm"],q["seed"])),{})
            require(q["complete"] and same(q.get("md_auc10"),actual.get("md_auc10")),f"oracle {folder.name}/{q['arm']}/{q['seed']}")
    false_rows=results.get("fp_audit",[])
    for model in {r["model"] for r in false_rows}:
        for level in ("fine","coarse"):
            for band in ("all","LT","Other","unlabelled"):
                vals=[r for r in false_rows if (r["model"],r["level"],r["band"])==(model,level,band)]
                require(len(vals)==5,f"visibility partition {model}/{level}/{band}")
                if len(vals)!=5:continue
                all_den=vals[0]["all_den"];known=vals[0]["known_den"]
                require(sum(r["count"] for r in vals)==all_den and sum(r["count"] for r in vals if r["category"]!="unknown")==known,
                        f"visibility denominators {model}/{level}/{band}")
                require(all(sum(r["reasons"].values())==r["count"] for r in vals),f"visibility reasons {model}/{level}/{band}")
        invisible=next(r["count"] for r in false_rows if (r["model"],r["level"],r["band"],r["category"])==(model,"fine","all","invisible"))
        removed=next((r["removed"] for r in oracle_rows if r["model"]==model and r["arm"]=="B"),None)
        require(removed==invisible,f"GT deletion count vs final invisible outputs {model}")
    windows=0
    for f in (d/"timings").glob("*/complete.json"):
        p=read(f);s=p["payload"];seen=set()
        for v in f.parent.glob("samples/*.json"):
            rec=read(v);sample=rec["payload"];key=(sample["pair_id"],sample["repeat"])
            require(rec["identity"]==p["identity"] and rec["digest"]==digest(sample) and key not in seen,str(v))
            seen.add(key)
            if sample["segments"]:
                seg=sample["segments"];require(same(sum(seg[k] for k in STAGES),seg["total"]),f"timing partition {v}")
        require(len(seen)==s["samples"]==s["pairs"]*s["repeats"],str(f))
        require(s["pairs"]==(2 if mode=="smoke" else 100) and s["warmup"]==(1 if mode=="smoke" else 30),f"window {f}")
        windows+=1
    require(len(read(d/"default_equivalence.json")["payload"]["pairs"])==8,"default reference size")
    require(set(status["sealed"].values())=={"NOT_RUN"},"sealed status")
    for f in ("latency_profile","sweep_k_thr","fp_audit","dustbin_pose_oracle","external_baselines"):
        with (d/(f+".csv")).open() as stream:require(bool(list(csv.DictReader(stream))),f"empty table {f}")
    out=dict(status="PASS" if not errors else "FAIL",run=d.name,mode=mode,source_sha=sha(__file__),configs=len(table),sweep_pair_receipts=total,
             oracle_pair_receipts=oracle_pairs,timing_windows=windows,errors=errors)
    write(d/"verification.json",out);return out


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("run",type=Path)
    result=check(p.parse_args().run)
    print(json.dumps(result,ensure_ascii=False))
    raise SystemExit(result["status"]!="PASS")
