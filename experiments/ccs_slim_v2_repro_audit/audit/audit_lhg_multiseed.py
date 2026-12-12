"""Paired seed AUC, exact trapezoid accounting, and ranked individual contributions."""
import numpy as np
from .common import ON, OFF, TP, grouped_auc, contributions, stats, csvfile
from .solver import errors_at


def concentration(deltas):
    ranked = sorted(deltas.items(), key=lambda x:(-x[1],x[0]))
    positive = [(k,v) for k,v in ranked if v>1e-12]
    negative = [v for _,v in ranked if v < -1e-12]
    net, gross = sum(deltas.values()),sum(v for _,v in positive)
    out = dict(net=net,positive=len(positive),negative=len(negative),zero=len(ranked)-len(positive)-len(negative),
               gross_positive=gross,gross_negative=sum(negative))
    for n in (3,5):
        top = sum(v for _,v in positive[:n])
        out[f"top{n}"] = top
        out[f"top{n}_net_pct"] = 100*top/net if net>1e-12 else None
        out[f"top{n}_positive_pct"] = 100*top/gross if gross>1e-12 else None
        out[f"remaining{n}"] = net-top
    return out,ranked


def paired(on, off, seeds, per_pair=False):
    rows, shifts = [], {}
    for seed in seeds:
        left,right = errors_at(on,seed),errors_at(off,seed)
        la,ra = grouped_auc(left),grouped_auc(right)
        for scene in ("overall",*TP):
            rows.append(dict(seed=seed,scope=scene,r1=la[scene],r0=ra[scene],delta=la[scene]-ra[scene]))
        if per_pair:
            c1,c0 = contributions(left),contributions(right)
            for key in c1:
                shifts.setdefault(key,[]).append(c1[key]-c0[key])
    summary = []
    for scope in ("overall",*TP):
        group = [r for r in rows if r["scope"]==scope]
        wins = sum(r["delta"]>0 for r in group)
        for field in ("r1","r0","delta"):
            summary.append(dict(scope=scope,metric=field,**stats([r[field] for r in group]),
                           r1_wins=wins,seeds=len(group),r1_win_pct=100*wins/len(group)))
    return rows,summary,shifts


def run(inputs, solver, out):
    left = inputs.pairs("p4_v2",ON,"tp")
    right = inputs.pairs("p4_v2",OFF,"tp")
    data = [solver.series(p,"original") for p in (left,right)]
    rows,summary,scores = paired(*data,solver.seeds,per_pair=True)
    means = {k:float(np.mean(v)) for k,v in scores.items()}
    info,ranked = concentration(means)
    avg = next(r["mean"] for r in summary if r["scope"]=="overall" and r["metric"]=="delta")
    if not np.isclose(info["net"],avg,rtol=0,atol=1e-9):
        raise AssertionError("Individual and scene-macro gains disagree")
    details = [dict(rank=i+1,scene=k[0],pair_id=k[1],mean_delta=v,
                    **{f"seed_{seed}":x for seed,x in zip(solver.seeds,scores[k])}) for i,(k,v) in enumerate(ranked)]
    csvfile(out/"lhg_multiseed_stability.csv",rows)
    csvfile(out/"lhg_multiseed_summary.csv",summary)
    csvfile(out/"lhg_pair_contributions.csv",details)
    csvfile(out/"lhg_concentration.csv",[info])
    return dict(rows=rows,summary=summary,concentration=info,top=details[:5])
