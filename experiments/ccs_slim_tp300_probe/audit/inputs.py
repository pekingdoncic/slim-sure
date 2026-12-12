from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tpbase import *

def validate(out,rows,ph):
    v=read(V3/"data_hashes.json");d=read(DG/"data_hashes.json")
    vb=read(V3/"identity.json")["details"]["base"];db=read(DG/"identity.json")
    check(vb["manifest"]["tp"]==db["manifest_sha"]["tp"]==sha(MAN),"archive TP manifest")
    expected=[[str(r["scene"]),r["pair_id"]] for r in cohort("full")]
    check(vb["samples"]["tp"]==expected and [[str(r["scene"]),r["pair_id"]] for r in read(DG/"cohort.json")["tp"]]==expected,"archive order")
    unique={}
    found=[]
    for r in rows:
        item=dict(scene=r["scene"],pair_id=r["pair_id"],protocol_sha256=ph)
        for i in (0,1):
            path=(ROOT/r["image"+str(i)]).resolve()
            if path not in unique:unique[path]=sha(path)
            h=unique[path]
            check(h==v[str(path)]==d[str(path)],"archived image bytes "+str(path))
            item.update({f"image{i}":r["image"+str(i)],f"image{i}_sha256":h})
        found.append(item)
    csvout(out/"TP_input_hashes.csv",found)
    return len(unique)
if __name__=="__main__":
    runcheck()
    for name in ("smoke","full"):
        out=BASE/"reports"/name/("tp300_"+name+"_01")
        print(name,validate(out,cohort(name),read(out/"identity.json")["protocol_sha256"]),flush=True)
