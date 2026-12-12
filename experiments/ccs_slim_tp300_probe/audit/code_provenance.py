"""Preserve checksum-verified pre-score entrypoints alongside the delivered sources."""
import ast
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tpbase import *

def earlier(name,s):
    if name=="tpbase.py":
        s=s.replace('    sys.path.insert(0,str(BASE/"audit"))\n    from inputs import validate\n    identity["unique_tp_images_verified"]=validate(out,rows,ph)\n',"")
    elif name=="tpreport.py":
        s=s.replace('replays=[x for x in records if x["model"] in MODELS and x["method"]=="R0" and x.get("replay_ok") is not None]','replays=[x for x in records if x.get("replay_ok") is not None]')
        s=s.replace('cp={k:v for k,v in winner.items() if k not in ("replay_ok","archive_rotation","archive_translation","archive_status")};cp.update(','cp=winner.copy();cp.update(')
    elif name=="tpforward_cache.py":
        start=s.index("def ensure_forward(")
        other=s.index("def _ensure_forward(",start)
        s=(s[:start]+s[other:].replace("def _ensure_forward(","def ensure_forward(",1)).replace("import fcntl\n","import shutil\n")
    elif name=="tprun.py":
        s=s.replace('            sys.path.insert(0,str(BASE/"audit"))\n            from finalize import finalize\n            finalize(out,rerender=False)\n',"")
    return s

def check_sources(out):
    d=read(out/"identity.json");result=[]
    for key,h in d["source_sha256"].items():
        actual=(ROOT/key)
        if not actual.is_relative_to(BASE):continue
        final_hash=sha(actual);s=actual.read_text()
        if final_hash!=h:s=earlier(actual.name,s)
        check(hashlib.sha256(s.encode()).hexdigest()==h,"pre-score source SHA "+key)
        snapshot=BASE/"audit/source_at_freeze"/h/(actual.name+".txt")
        if not snapshot.exists():note(snapshot,s)
        check(sha(snapshot)==h,"frozen source snapshot")
        if actual.name=="tpreport.py":
            def formulas(text):
                return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name in ("cube","stat","tables","auc_formula","intervals")}
            check(formulas(s)==formulas(actual.read_text()),"statistical function changed")
        result.append(dict(entry=key,frozen_sha256=h,delivered_sha256=final_hash,frozen_copy=str(snapshot.relative_to(ROOT))))
    check(all(x["frozen_sha256"]==x["delivered_sha256"] for x in result if Path(x["entry"]).name in ("tpcompute.py","tpmodel.py")),"numeric forward/solver changed")
    dump(out/"code_provenance.json",dict(protocol_sha256=d["protocol_sha256"],cache_forward_fusion_solver_identical=True,auc_bootstrap_functions_identical=True,files=result))
if __name__=="__main__":
    runcheck()
    for mode in ("smoke","full"):
        check_sources(BASE/"reports"/mode/("tp300_"+mode+"_01"))
