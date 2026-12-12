"""Independent cross-checks on the published CSVs and the paired seed/geometry ledger."""
import csv
from collections import Counter, defaultdict
from math import isclose
from .common import ON, OFF, SIX, DEPLOY, read, write
from .audit_1029 import CLASSES


def table(out,name):
    with (out/name).open(newline="") as f:
        return list(csv.DictReader(f))


def check(out):
    data=read(out/"audit_summary.json")
    seeds=data["seeds"]
    cases=table(out,"1029_pairs.csv")
    aggregate=table(out,"1029_failure_breakdown.csv")
    assert len(cases)==400 and len(aggregate)==24
    counts=Counter((q["config"],q["category"]) for q in cases)
    for group in aggregate:
        assert counts[group["config"],group["category"]]==int(group["count"])
    grouped={cfg:{q["pair_id"]:q["category"] for q in cases if q["config"]==cfg} for cfg in (ON,OFF,SIX,DEPLOY)}
    assert len(grouped[ON])==100 and all(set(m)==set(grouped[ON]) for m in grouped.values())
    flip={(x["first"],x["second"],x["pair_id"]) for x in table(out,"1029_flips.csv")}
    expected={(a,b,k) for a,b in ((ON,OFF),(DEPLOY,ON)) for k in grouped[a]
              if (grouped[a][k]==CLASSES[-1])!=(grouped[b][k]==CLASSES[-1])}
    assert flip==expected
    lhg=table(out,"lhg_multiseed_stability.csv")
    contrast=table(out,"lhg_order_control.csv")
    for tab in (lhg,contrast):
        assert len(tab)==4*len(seeds)
        for seed in seeds:
            group=[q for q in tab if int(q["seed"])==seed]
            macro=next(q for q in group if q["scope"]=="overall")
            for fld in ("r1","r0","delta"):
                assert isclose(float(macro[fld]),sum(float(q[fld]) for q in group if q["scope"]!="overall")/3,abs_tol=1e-9)
            assert isclose(float(macro["delta"]),float(macro["r1"])-float(macro["r0"]),abs_tol=1e-9)
    contributions=table(out,"lhg_pair_contributions.csv")
    assert len({(q["scene"],q["pair_id"]) for q in contributions})==len(contributions)==300
    for seed in seeds:
        measured=next(float(q["delta"]) for q in lhg if q["scope"]=="overall" and int(q["seed"])==seed)
        assert isclose(sum(float(q["seed_"+str(seed)]) for q in contributions),measured,abs_tol=1e-9)
    for q in contributions:
        assert isclose(float(q["mean_delta"]),sum(float(q["seed_"+str(i)]) for i in seeds)/len(seeds),abs_tol=1e-10)
    paired=table(out,"historical_pair_differences.csv")
    controls=table(out,"solver_order_controls.csv")
    repeats=table(out,"forward_repeat_pairs.csv") if (out/"forward_repeat_pairs.csv").exists() else []
    populations={("p4_v2","tp"):300,("p4_v2","md"):256,("P2","md"):256}
    for g,n in populations.items():
        sub=[q for q in paired if (q["model"],q["domain"])==g]
        assert len({(q["scene"],q["pair_id"]) for q in sub})==len(sub)==n
        metrics=next(q for q in data["repro"]["attribution"] if (q["model"],q["domain"])==g)
        assert sum(int(q["historical_n"])!=int(q["current_n"]) for q in sub)==metrics["count_changed"]
        assert isclose(sum(float(q["macro_auc_contribution_change"]) for q in sub),metrics["observed_delta"],abs_tol=1e-8)
        cs=[q for q in controls if (q["model"],q["domain"])==g]
        assert len(cs)==2*len(seeds) and all(0<=int(q["changed_pairs"])<=n for q in cs)
        if metrics["historical_raw_pairs"]==0:
            for profile in ("deterministic_fp16","default_fp16"):
                rs=[q for q in repeats if (q["model"],q["domain"])==g and q["profile"]==profile]
                assert len({(q["scene"],q["pair_id"]) for q in rs})==len(rs)==30
    cert=dict(status="PASS",category_rows=len(aggregate),classified_pairs=len(cases),flips=len(flip),
              lhg_seed_scene_rows=len(lhg),lhg_order_scene_rows=len(contrast),pair_contributions=len(contributions),
              historical_paired_records=len(paired),solver_control_auc_rows=len(controls),
              repeated_forward_profile_pairs=len(repeats),new_forwards_evidenced=2*len(repeats),
              landlock_abi=data["landlock_abi"],protected_git_equal=data["protected_git_equal"])
    write(out/"verification.json",cert)
    return cert
