"""Read back the persisted artifacts, including packed geometrical masks and the offline ledger."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tpbase import *
from tpcompute import COMMON,EXTRA,FIVE
from tpreport import cube,tables,validate_csv
from collections import defaultdict,Counter
import base64,gzip,re

def verify(out):
    identity=read(out/"identity.json");rows=cohort(identity["mode"]);result=read(out/"run_status.json")
    check(result["phase"]=="COMPLETE" and result["stages"]=="ABC","run not complete")
    check(sha(out/"protocol_frozen.md")==identity["protocol_sha256"],"frozen protocol SHA")
    selected=result["selected"]
    check(result["r0_drift"]==result["old_u5_drift"]==0,"historical drift")
    audits=csvin(out/"cache_audit.csv")
    check(all(x["protocol_sha256"]==identity["protocol_sha256"] for x in audits),"audit pre-registration")
    check(len([a for a in audits if a["status"]=="VERIFIED"])==5*len(rows),"stage A audited coverage")
    allrows=csvin(out/"pair_results.csv")
    ids=[r["pair_id"] for r in rows];coverage=defaultdict(list)
    for x in allrows:coverage[x["model"],x["method"],x["perm"]].append(x["pair_id"])
    check(all(v==ids for v in coverage.values()),"native IDs/order lost in ledger")
    models=list(dict.fromkeys(x["model"] for x in allrows if x["model"]!="oracle_select_A_B"))
    counts=Counter()
    for m in models:
        arms=COMMON+EXTRA if m in (selected,"S832","FUSE","RoMa","LoMa") else COMMON
        for r in rows:
            p,j=paths(out,m,r);state=read(j)
            check(state["artifact_sha"]==sha(p) and set(state["completed"])==set(arms),"raw receipt/arms")
            counts["pair_npz"]+=1
            bytrial={(x["method"],x["perm"]):x for x in state["records"]}
            with np.load(p) as z:
                n=len(z["p"])
                check(np.array_equal(z["native_index"],np.arange(n)) and np.array_equal(z["T_0to1"],r["T_0to1"]),"native/GT export")
                check(np.unpackbits(z["sampson_pass"])[:n].sum()==state["geometry"]["good"],"Sampson mask")
                orders={}
                for name in arms:
                    reps=5 if name in FIVE else 1
                    for i in range(reps):
                        x=bytrial[name,i];prefix=f"{name}_{i}"
                        ix=z[prefix+"_indices"]
                        check(fingerprint(ix)==x["permutation_sha"] and len(ix)==n,"permutation bytes")
                        base=("random",i) if name in FIVE else ("space",0) if "space" in name else ("native",0)
                        val=(x["permutation_sha"],x["normalized_solver_sha"],x["ordered_sha"])
                        if base in orders: check(val==orders[base],"paired solver input changed")
                        orders[base]=val
                        for field,key in (("estimate_mask","estimate_inliers"),("recover_mask","inliers")):
                            if x[key] is None:continue
                            check(np.unpackbits(z[prefix+"_"+field])[:n].sum()==x[key],"solver mask/inliers")
                            counts["solver_masks"]+=1
                        counts["observed_solver_records"]+=1
                if m=="FUSE":
                    for side,key in enumerate(("a","b")):
                        ref=paths(out,selected if side==0 else "S832",r)[0]
                        with np.load(ref) as src:
                            mapping=z[key+"_to_fused"];keep=z[key+"_kept"]
                            check(len(mapping)==len(src["p"]),"fusion source completeness")
                            if len(mapping):
                                for k in ("p","q"):
                                    d=((src[k]-z[k][mapping])**2).sum(1)
                                    check(np.all(d<=4+1e-12) and np.all(d[keep]==0),"dual endpoint dedup")
                                check(np.all(z["source_branch"][mapping[keep]]==side) and np.array_equal(z["source_native_index"][mapping[keep]],np.flatnonzero(keep)),"fusion retained source mapping")
                        counts["fusion_branches"]+=1
    for s in SCENES:
        rr=[r for r in rows if str(r["scene"])==s]
        for x in csvin(out/"failure_migration.csv"):
            if x["scene"]==s:check(sum(int(x[k]) for k in ("both_pass","a_only","b_only","both_fail"))==len(rr),"migration denominator")
    txt=(out/"FINAL_TP_REPORT.html").read_text()
    data=json.loads(gzip.decompress(base64.b64decode(re.search(r'zip="([A-Za-z0-9+/=]+)"',txt)[1])))
    check(len(data)==1+len(allrows) and not {"p","q","K0","T_0to1","points"}&set(data[0]),"HTML arrays or incomplete ledger")
    check(len(allrows)==counts["observed_solver_records"]+6*len(rows),"oracle cardinality")
    board,scenes=tables(cube(allrows,rows));err=validate_csv(out,rows,board,scenes)
    check(all(read(out/"external_status.json")[m]["status"] in ("SKIPPED","COMPLETE") for m in ("RoMa","LoMa")),"external provenance")
    final=dict(status="PASS",cohort=len(rows),models=models,selected=selected,protocol_sha256=identity["protocol_sha256"],
        independent_auc_max_error=err,native_order_all_arms=True,html_records=len(allrows),oracle_records=6*len(rows),**counts)
    dump(out/"acceptance.json",final)
    print(json.dumps(final),flush=True)

if __name__=="__main__":
    runcheck()
    verify(Path(sys.argv[1]).resolve())
