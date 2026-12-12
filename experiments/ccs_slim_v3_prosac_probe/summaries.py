from collections import defaultdict
import numpy as np
from science import grid_count,native_auc,unpacked


def key(r):
    return r["model"],r["dataset"],r["scene"],r["pair_id"],r["direction"]


def by_method(rows):
    table=defaultdict(dict)
    for r in rows:
        k=key(r)
        if k in table[r["method"]]:raise ValueError("duplicate result "+str(k))
        table[r["method"]][k]=r
    return table


def values(rows,auc=native_auc):
    if not rows:return {f"auc@{n}":None for n in (5,10,20)}
    groups=defaultdict(list)
    for r in rows:groups[r["scene"]].append(r["pose_deg"])
    sub=[auc(errors) for errors in groups.values()]
    return {k:float(np.mean([v[k] for v in sub])) for k in sub[0]}


def summarize(proto,rows,auc=native_auc):
    table=by_method(rows); main=[]; deltas=[]; cover=[]; migration=[]
    for model in proto["weights"]:
        plan=[p for p in proto["plan"] if p["model"]==model]
        for dom in ("md","tp"):
            scenes=sorted({p["scene"] for p in plan if p["dataset"]==dom})
            for scene in [*scenes,"ALL"]:
                ks={key(p) for p in plan if p["dataset"]==dom and (scene=="ALL" or p["scene"]==scene)}
                common=set(ks).intersection(*(set(table[m]) for m in "ABCD"))
                begun=ks.intersection(set().union(*(set(x) for x in table.values())))
                track=dict(model=model,dataset=dom,scene=scene)
                cover.append(dict(**track,planned=len(ks),started=len(begun),common=len(common),unrun=len(ks-begun),partial=len(begun-common),
                    **{f"failed_{m}":sum(table[m][k]["status"]!="ok" for k in ks.intersection(table[m])) for m in "ABCD"}))
                for spec in proto["methods"]:
                    m=spec["name"]
                    take=common if m in ("A","B","C","D") else common.intersection(table[m])
                    rr=[table[m][k] for k in sorted(take)]
                    main.append(dict(**track,method=m,n=len(rr),failed=sum(x["status"]!="ok" for x in rr),
                        sort_s=sum(x["sort_s"] for x in rr),solve_s=sum(x["solve_s"] for x in rr),total_s=sum(x["total_s"] for x in rr),**values(rr,auc)))
                contrasts=[("C-A","C","A"),("C-B","C","B"),("D-C","D","C")]
                for spec in proto["methods"]:
                    m=spec["name"]
                    if m not in "ABCD":contrasts.append((m+"-C",m,"C" if not m.startswith("D_") else "D"))
                for tag,left,right in contrasts:
                    take=sorted(ks.intersection(table[left],table[right]))
                    aa=values([table[left][k] for k in take],auc);bb=values([table[right][k] for k in take],auc)
                    deltas.append(dict(**track,comparison=left+"-"+right,n=len(take),
                        **{t:aa[t]-bb[t] if aa[t] is not None else None for t in aa}))
                if proto["mode"]=="full":
                    bs=["B"]+[s["name"] for s in proto["methods"] if s["name"].startswith("B_p")]
                    take=sorted(ks.intersection(table["C"],*(table[m] for m in bs)))
                    cc=values([table["C"][k] for k in take],auc)
                    vv=[values([table[m][k] for k in take],auc) for m in bs]
                    deltas.append(dict(**track,comparison="C-mean(B permutations)",n=len(take),
                        **{t:cc[t]-float(np.mean([v[t] for v in vv])) if take else None for t in cc}))
        for cohort,wanted in [("all_100",None),("old_P4_both_fail_93",set(proto["fixed_93"]))]:
            for spec in proto["methods"]:
                m=spec["name"]
                ks=sorted(k for k in table[m].keys()&table["A"].keys() if k[0]==model and k[1:3]==("tp","1029") and (wanted is None or k[3] in wanted))
                new=[k[3] for k in ks if table[m][k]["success10"] and not table["A"][k]["success10"]]
                lost=[k[3] for k in ks if table["A"][k]["success10"] and not table[m][k]["success10"]]
                migration.append(dict(model=model,cohort=cohort,method=m,n=len(ks),success=sum(table[m][k]["success10"] for k in ks),
                    rescued=len(new),lost=len(lost),rescued_ids=new,lost_ids=lost))
    return dict(main=main,deltas=deltas,coverage=cover,migration=migration)


def geometry(block,acc,fixed):
    data=block["data"]; raw={k:unpacked(block["raw"][k]) for k in ("p","q","epi_pass")}
    dom=data["dataset"]; special=dom=="tp" and data["scene"]=="1029"
    cohorts=[dom+"_all"]
    if special:cohorts+=["1029_all"]+(["1029_fixed93"] if data["pair_id"] in fixed else [])
    for entry in block["methods"]:
        r=entry["row"];ix=unpacked(entry["indices"])
        for label,budget in ([("all",len(ix)),("top50",50),("top100",100)] if special else [("all",len(ix))]):
            ids=ix[:budget]; good=raw["epi_pass"][ids];good_ids=ids[good]
            counts=dict(pairs=1,matches=len(ids),qualified=int(good.sum()))
            for i,name in enumerate(("p","q")):
                wh=data["meta"]["wh"][i]
                qn,den=grid_count(raw[name][good_ids],wh)
                an,_=grid_count(raw[name][ids],wh)
                counts.update({f"q{i}":qn,f"cells{i}":den,f"occupied{i}":an})
            for cohort in cohorts:
                if label!="all" and cohort in ("md_all","tp_all"):continue
                k=(r["model"],cohort,r["method"],label)
                for field,n in counts.items():acc[k][field]+=n


def geo_rows(acc):
    return [dict(model=k[0],cohort=k[1],method=k[2],prefix=k[3],**v) for k,v in sorted(acc.items())]
