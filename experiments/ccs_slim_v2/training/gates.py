import math
import numpy as np
import yaml
from ..common import EXP

GO = "GO"
NO = "NO_GO"
MISSING = "INSUFFICIENT_EVIDENCE"


def bootstrap(new, old, scenes):
    names = sorted(scenes)
    if len(names)!=8 or set(names)!=set(new) or set(names)!=set(old):
        return {}
    if any(new[s] is None or old[s] is None for s in names):
        return {}
    diff = np.array([new[s]-old[s] for s in names], dtype=float)
    rng = np.random.default_rng(66)
    samples = diff[rng.integers(0,8,(2000,8))].mean(axis=1)
    lo,hi = np.percentile(samples,[2.5,97.5])
    return dict(point_pp=float(diff.mean()),lower_pp=float(lo),upper_pp=float(hi),
                scene_diff_pp=dict(zip(names,diff.tolist())),seed=66,replicates=2000)


def same(a,b,keys):
    return all(a.get(k) is not None and a.get(k)==b.get(k) for k in keys)


def comparable(a,b,domain):
    base=("budget","resolution","eval_precision","seeds","initial_sha","manifest_sha","solver_sha")
    if not same(a,b,base) or a["resolution"] != 1216:
        return False
    if (not a.get("budget_verified") or not b.get("budget_verified") or
            not a.get("checkpoint_verified") or not b.get("checkpoint_verified") or
            not same(a,b,("train_precision",))):
        return False
    if domain=="speed":
        return (a.get("speed_complete") and b.get("speed_complete") and
                same(a,b,("cohort_sha","gpu_uuid","speed_protocol")))
    return (a.get(domain+"_complete") and b.get(domain+"_complete") and
            same(a,b,(domain+"_cohort",domain+"_aggregation")) and
            (domain!="md" or same(a,b,("texture_sha",))))


def diff(a,b,key,domain):
    if not comparable(a,b,domain) or a.get(key) is None or b.get(key) is None:
        return None
    return round(a[key]-b[key],10)


def status(values):
    return NO if NO in values else MISSING if MISSING in values or not values else GO


def criterion(value,op,limit):
    ok = None if value is None or not math.isfinite(value) else {
        ">=":value>=limit, ">":value>limit, "<=":value<=limit}[op]
    return dict(value=value,operator=op,limit=limit,status=MISSING if ok is None else GO if ok else NO)


def evaluate(rows,ci):
    gate = yaml.safe_load((EXP/"gate.yaml").read_text())
    p1,p3old,p3,p4=(rows.get(k,{}) for k in ("P1","P3_v1","P3_v2","P4_v2"))
    def quality(a,b,spec):
        return {key:criterion(diff(a,b,key,domain),">=",spec[field]) for key,domain,field in (
                ("other_pct","md","other_min_pp"),("md_auc10","md","md10_min_pp"),("tp_auc10","tp","tp10_min_pp"))}
    g3,g4=gate["p3"],gate["p4"]
    p3rules=quality(p3,p3old,g3)
    p3rules.update(lt_pp=criterion(diff(p3,p3old,"lt_pct","md"),">=",g3["lt_min_pp"]),
                   pool_pp=criterion(diff(p3,p3old,"pool_pct","md"),">",0.))
    p4rules=quality(p4,p3,g4)
    p4rules["ci_lower_pp"]=criterion(ci.get("lower_pp") if comparable(p4,p3,"md") else None,
                                     ">",g4["lt_ci_lower_strict_pp"])
    def ratio(key):
        return p4[key]/p1[key] if comparable(p4,p1,"speed") and p1.get(key) and p4.get(key) is not None else None
    resource={key:criterion(ratio(key),"<=",gate["resources"][field]) for key,field in (
              ("infer_reserved_gib","reserved_ratio_max"),("median_ms","latency_ratio_max"))}
    def group(rules):
        return dict(status=status([r["status"] for r in rules.values()]),criteria=rules)
    groups = {"p3":group(p3rules),"p4":group(p4rules),"resources":group(resource)}
    return dict(**groups,overall=status([g["status"] for g in groups.values()]),
                exploratory=dict(halo_95=criterion(p3.get("halo_pct"),">=",g3["exploratory_halo_pct"]),
                  historical_gain=criterion(diff(p4,p3,"lt_pct","md"),">=",g4["historical_lt_target_pp"]),
                  reserved=criterion(p4.get("infer_reserved_gib"),"<=",gate["resources"]["exploratory_reserved_gib"]),
                  latency=criterion(p4.get("median_ms"),"<=",gate["resources"]["exploratory_latency_ms"])))
