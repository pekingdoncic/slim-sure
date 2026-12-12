"""Recalculate published quantitative results using one HTML file and the Python standard library."""
import base64
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
import re


def auc(rows,t):
    groups=defaultdict(list)
    for r in rows:
        v=r["pose_deg"]
        groups[r["scene"]].append(math.inf if v is None else v)
    per=[]
    for e in groups.values():
        x0=y0=area=0.
        for i,x in enumerate(sorted(e),1):
            if x>=t:break
            y=i/len(e);area+=(x-x0)*(y+y0)/2;x0,y0=x,y
        per.append(100*(area+(t-x0)*y0)/t)
    return sum(per)/len(per) if per else None


def verify_html_alone(file):
    by=defaultdict(dict); cfg=None
    for line in Path(file).open(encoding="utf8"):
        if line.startswith('<script id="experiment"'):
            cfg=json.loads(line.split(">",1)[1].rsplit("</script>",1)[0])
        elif line.startswith('<script id="p') and 'type="application/octet-stream"' in line:
            b=json.loads(gzip.decompress(base64.b64decode(line.split(">",1)[1].split("<",1)[0],validate=True)))
            for item in b["methods"]:
                r=item["row"];k=(r["model"],r["dataset"],r["scene"],r["pair_id"],r["direction"])
                if k in by[r["method"]]:raise ValueError("duplicate pair")
                success=r["status"]=="ok"
                pose=max(r["rotation_deg"],r["translation_deg"]) if success else None
                if pose!=r["pose_deg"] or (success and pose<=10)!=r["success10"]:raise ValueError("raw pose/threshold mismatch")
                by[r["method"]][k]=r
    if cfg is None:raise ValueError("missing embedded protocol")
    stats=cfg["statistics"]; proto=cfg["protocol"]; maxdiff=0.
    def within(a,b):
        nonlocal maxdiff
        if a is None or b is None:
            if a is not b:raise ValueError("empty denominator disagreement")
        else:
            diff=abs(a-b);maxdiff=max(diff,maxdiff)
            if diff>proto["auc_atol"]:raise ValueError("AUC exceeds tolerance")
    def subset(line,methods):
        registered={(p["model"],p["dataset"],p["scene"],p["pair_id"],p["direction"]) for p in proto["plan"]
            if p["model"]==line["model"] and p["dataset"]==line["dataset"] and (line["scene"]=="ALL" or line["scene"]==p["scene"])}
        return sorted(registered.intersection(*(set(by[m]) for m in methods)))
    for r in stats["main"]:
        m=r["method"];keys=subset(r,["A","B","C","D",m]); rows=[by[m][k] for k in keys]
        if len(rows)!=r["n"] or sum(x["status"]!="ok" for x in rows)!=r["failed"]:raise ValueError("failed denominator")
        for t in (5,10,20):within(auc(rows,t),r["auc@"+str(t)])
    for r in stats["deltas"]:
        if r["comparison"]=="C-mean(B permutations)":
            l="C";refs=["B"]+[x["name"] for x in proto["methods"] if x["name"].startswith("B_p")]
        else:
            l,rr=r["comparison"].split("-",1);refs=[rr]
        keys=subset(r,[l,*refs])
        if len(keys)!=r["n"]:raise ValueError("contrast denominator")
        for t in (5,10,20):
            delta=None
            if keys:
                first=auc([by[l][k] for k in keys],t)
                delta=first-sum(auc([by[m][k] for k in keys],t) for m in refs)/len(refs)
            within(delta,r["auc@"+str(t)])
    for r in stats["migration"]:
        m=r["method"]; fixed=set(proto["fixed_93"])
        keys=sorted(k for k in set(by["A"])&set(by[m]) if k[:3]==(r["model"],"tp","1029") and (r["cohort"]=="all_100" or k[3] in fixed))
        rescued=[k[3] for k in keys if by[m][k]["success10"] and not by["A"][k]["success10"]]
        lost=[k[3] for k in keys if by["A"][k]["success10"] and not by[m][k]["success10"]]
        if (rescued,lost,len(keys))!=(r["rescued_ids"],r["lost_ids"],r["n"]):raise ValueError("1029 paired migration")
    return dict(status="PASS",input_files=1,method_rows=sum(map(len,by.values())),max_auc_difference=maxdiff)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("html",type=Path)
    print(json.dumps(verify_html_alone(p.parse_args().html)))
