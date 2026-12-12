"""Six exclusive pose outcomes on the same 100 Texture-Poor 1029 pairs."""
import numpy as np
from tqdm import tqdm
from .common import ON, OFF, SIX, DEPLOY, csvfile

CLASSES = ("insufficient_matches","solver_failed","rot_fail_only","trans_fail_only","both_fail","success_le10")


def classify(row):
    if row["n_matches"] < 5:
        return CLASSES[0]
    r, t = row["rotation_error"],row["translation_error"]
    if row["solver_status"] != "ok" or r is None or t is None or not np.isfinite([r,t]).all():
        return CLASSES[1]
    if r > 10 and t > 10:
        return CLASSES[4]
    if r > 10:
        return CLASSES[2]
    if t > 10:
        return CLASSES[3]
    return CLASSES[5]


def breakdown(rows):
    result = []
    for category in CLASSES:
        sub = [row for row in rows if classify(row)==category]
        out = dict(category=category,count=len(sub),pct=100*len(sub)/len(rows))
        for field in ("n_matches","epi","rotation_error","translation_error"):
            values = [row[field] for row in sub if row[field] is not None and np.isfinite(row[field])]
            out["median_"+field] = float(np.median(values)) if values else None
        result.append(out)
    assert sum(row["count"] for row in result)==len(rows)
    return result


def run(inputs, out):
    stats = []
    config_rows = {}
    details = []
    for config in tqdm((ON,OFF,SIX,DEPLOY),desc="1029 saved poses"):
        rows = {key:p.row for key,p in inputs.pairs("p4_v2",config,"tp").items() if key[0]=="1029"}
        if len(rows) != 100:
            raise ValueError("Expected 100 distinct 1029 pairs")
        config_rows[config] = rows
        stats += [dict(config=config,**v) for v in breakdown(list(rows.values()))]
        for (scene,uid),v in rows.items():
            details.append(dict(config=config,scene=scene,pair_id=uid,category=classify(v),
                **{k:v[k] for k in ("n_matches","epi","rotation_error","translation_error","solver_status")}))
    flips = []
    for first,second in ((ON,OFF),(DEPLOY,ON)):
        for key,a in config_rows[first].items():
            b = config_rows[second][key]
            ca,cb = classify(a),classify(b)
            if (ca == CLASSES[-1]) == (cb == CLASSES[-1]):
                continue
            row = dict(scene=key[0],pair_id=key[1],first=first,second=second,first_category=ca,second_category=cb,
                       winner=first if ca==CLASSES[-1] else second)
            for tag,obj in (("first",a),("second",b)):
                for field in ("n_matches","epi","rotation_error","translation_error"):
                    row[tag+"_"+field] = obj[field]
            flips.append(row)
    csvfile(out/"1029_failure_breakdown.csv",stats)
    csvfile(out/"1029_pairs.csv",details)
    csvfile(out/"1029_flips.csv",flips,("scene","pair_id","first","second","first_category","second_category","winner"))
    return stats,flips
