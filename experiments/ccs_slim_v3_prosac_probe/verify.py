"""Read published HTML back, validate the original typed solver inputs and independently integrate AUC."""
import base64
import csv
import gzip
from html.parser import HTMLParser
import json
import math
from pathlib import Path
import re

import numpy as np
from archive import check,compact,load_pair,fingerprint
from science import AUC_TOL,Method,normalized,ordered_sha,rank_inputs,sampson,unpacked
from summaries import summarize


class Resources(HTMLParser):
    def __init__(self):
        super().__init__();self.external=[]
    def handle_starttag(self,tag,attrs):
        for k,v in attrs:
            if k in ("src","href","srcset","action","poster") and v and not v.startswith(("#","data:")):
                self.external.append((tag,k,v))


def independent_auc(errors):
    xs=[0.]+sorted(float("inf") if x is None else x for x in errors)
    out={}
    for t in (5,10,20):
        area=0.;x0=0.;r0=0.
        for j,x in enumerate(xs[1:],1):
            if x>=t:break
            r=j/len(errors)
            area+=(x-x0)*(r+r0)/2
            x0,r0=x,r
        out["auc@"+str(t)]=100*(area+(t-x0)*r0)/t
    return out


def verify(path,cache,cohorts,ledger):
    cfg=None
    seen=[]; rows=[]; points=0; masks=0; decoded=0; mismatches=[]
    inspector=Resources(); sample=None; fallback=None
    for line in Path(path).open(encoding="utf8"):
        if line.startswith('<script id="experiment"'):
            cfg=json.loads(line.split(">",1)[1].rsplit("</script>",1)[0])
            continue
        match=re.fullmatch(r'<script id="(p[0-9]+)" type="application/octet-stream">([A-Za-z0-9+/=]+)</script>\s*',line)
        if not match:
            inspector.feed(line)
            continue
        check(cfg is not None,"embedded protocol must precede pairs")
        block=json.loads(gzip.decompress(base64.b64decode(match[2],validate=True)))
        data=block["data"]; it=cfg["items"][decoded]
        check(it["block"]==match[1] and (it["model"],it["pair_id"])==(data["model"],data["pair_id"]),"embedded pair selection")
        pre,orig=load_pair(cache,it["model"],it,cohorts[it["dataset"]][it["manifest_ordinal"]])
        raw={k:unpacked(v) for k,v in block["raw"].items()}
        for k,v in orig.items():
            check(v.dtype.str==raw[k].dtype.str and v.shape==raw[k].shape and v.tobytes()==raw[k].tobytes(),"raw readback "+k)
        for f in ("meta","frames","archive_blob","archive_receipt","live_id_status","score_source"):
            check(data[f]==pre[f],"raw pair metadata "+f)
        errors,valid,passed=sampson(data["meta"],orig["p"],orig["q"])
        for k,v in (("sampson_px2",errors),("sampson_valid",valid),("epi_pass",passed)):
            check(np.array_equal(raw[k],v),"sampson readback "+k)
        n=len(orig["p"]);points+=n
        records=[]
        for item in block["methods"]:
            row=item["row"]; records.append(row); rows.append(row)
            s=next(s for s in cfg["protocol"]["methods"] if s["name"]==row["method"])
            ix=unpacked(item["indices"]); check(ix.dtype==np.int32 and len(ix)==row["sent_n"] and len(set(ix))==len(ix) and (ix>=0).all() and (ix<n).all(),"retained membership")
            reg,details,extra=rank_inputs(Method(**s),data,orig)
            check(np.array_equal(ix,reg) and all(row[k]==v for k,v in details.items()),"actual ordering/seed")
            for k,d in extra.items():check(np.array_equal(unpacked(item[k]),unpacked(d)),"noisy rank array")
            p,q,score=[orig[k][ix] for k in ("p","q","score")]
            check(fingerprint(ix)==row["permutation_sha"] and ordered_sha(p,q,score,ix)==row["ordered_input_sha"],"ordered input reconstruction")
            check(ordered_sha(orig["p"],orig["q"],orig["score"],orig["native_index"])==row["native_input_sha"],"native input hash")
            if row["normalized_solver_sha"] is not None:
                check(ordered_sha(*normalized(data["meta"],p,q))==row["normalized_solver_sha"],"actual OpenCV input hash")
            for field,num in (("estimate_mask","estimate_inliers"),("recover_mask","inliers")):
                if item[field] is None:check(row[num] is None,"absent mask")
                else:
                    mask=unpacked(item[field]);check(mask.shape==(len(ix),) and np.count_nonzero(mask)==row[num],"mask/index alignment")
                    masks+=1
            if row["method"]=="A" and not row["replay_ok"]:mismatches.append(row)
        if set("ABCD")<={x["method"] for x in records}:
            if fallback is None:fallback=records[:4]
            if sample is None and data["scene"]=="1029":sample=records[:4]
        seen.append(match[1]);decoded+=1
    inspector.close()
    check(cfg is not None and not inspector.external,"offline HTML resource references")
    check(seen==[i["block"] for i in cfg["items"]] and rows==ledger,"ledger row count/values/order")
    with (Path(path).parent/"pair_results.csv").open() as f:
        csvrows=list(csv.DictReader(f))
    check(len(csvrows)==len(rows) and all((x["method"],x["pair_id"],x["ordered_input_sha"])==(y["method"],y["pair_id"],y["ordered_input_sha"]) for x,y in zip(csvrows,rows)),"CSV against HTML ledger")
    measured=summarize(cfg["protocol"],rows,independent_auc)
    expect=cfg["statistics"]
    for k in ("coverage","migration"):check(measured[k]==expect[k],"HTML-only "+k)
    maxdiff=0.
    for cat in ("main","deltas"):
        check(len(measured[cat])==len(expect[cat]),"summary row count")
        for a,b in zip(measured[cat],expect[cat]):
            for k,v in a.items():
                if k.startswith("auc@") and v is not None:
                    diff=abs(v-b[k]);maxdiff=max(maxdiff,diff);check(diff<=AUC_TOL,"AUC readback")
                else:check(v==b[k],"failure/count/contrast denominator "+k)
    return dict(status="PASS",pairs=decoded,raw_matches=points,method_rows=len(rows),mask_arrays=masks,failed_rows=sum(r["status"]!="ok" for r in rows),
        replay_differences=len(mismatches),first_divergence=mismatches[0] if mismatches else None,max_auc_delta=maxdiff,
        html_external_references=inspector.external,example=sample or fallback or [],example_rule="first comparable 1029" if sample else "first comparable pair",
        checks=["Typed arrays, shapes, original order and archived metadata matched read-only inputs","Method permutations and real normalized OpenCV inputs reconstructed by hash",
            "Estimator/recoverPose masks aligned to exact indices","Ledger, failures, per-scene coverage and 1029 rescue/loss IDs agreed",
            "AUC and contrasts recalculated from HTML-only angles using independent scalar integration","No external script/data references"])
