"""Recheck the frozen model and evidence at the boundary to the official sample loader."""
from pathlib import Path
from ..common import OLD, code_identity, digest, maybe, read, sha, verify_protocol

DOMAINS=("texturepoor","megadepth","scannet")


def permission(mode,flag,overall,full_dev,frozen,matched_budget):
    if mode in ("smoke","short"):
        return "abbreviated mode"
    if not flag:
        return "no explicit --eval-sealed-test"
    if overall!="GO" or not full_dev:
        return "P4 gate or complete development evidence missing"
    if not matched_budget:
        return "same-budget reference unavailable"
    if not frozen:
        return "model/solver/manifest/configuration freeze missing"
    return None


def development_proof(state):
    from .evidence import expected, jsonlines
    frozen=expected()
    root=Path(state["output"])/"p4_v2/R1216"
    ledger={}
    for key,domain in (("md","megadepth"),("tp","texturepoor")):
        path=root/"selected"/(domain+".json")
        v=maybe(path)
        if (v.get("run_id")!=state["run_id"] or v.get("model")!="p4_v2" or v.get("status")!="PASS"
            or v.get("split")!="dev" or v.get("side")!=1216 or v.get("domain")!=domain
            or (key=="md" and v.get("mechanism_status")!="PASS") or not v.get("pair_records")):
            return None
        pairs=root/v["pair_records"]
        if not pairs.resolve().is_relative_to(root.resolve()):
            return None
        ids=[(str(r["scene"]),str(r["pair_id"])) for r in jsonlines(pairs)]
        if set(ids)!=frozen[key] or len(ids)!=len(frozen[key]) or len(ids)!=v.get("global_metrics",{}).get("pairs"):
            return None
        ledger[domain]=dict(metrics=sha(path),pairs=sha(pairs),count=len(ids))
    return ledger


def require_sealed(args):
    if args.mode in ("smoke","short") or not args.eval_sealed_test:
        raise PermissionError("sealed loader requires eligible mode and explicit authorization")
    report=Path(args.report)
    state=read(report/"run.json")
    f=maybe(report/"sealed_freeze.json")
    gate=maybe(report/"gate_receipt.json")
    spec=state["science"]
    reason=permission(args.mode,args.eval_sealed_test,gate.get("overall"),f.get("full_dev"),bool(f),f.get("same_budget"))
    if reason:
        raise PermissionError(reason)
    model=read(report/"selection.json")["p4_v2"]
    proof=development_proof(state)
    checks=(bool(proof) and proof==f.get("development"),model["identity"]==state["identity"],args.run_id==state["run_id"]==gate.get("run_id"), args.mode==state["mode"],
            f.get("identity")==state["identity"]==digest(spec),f.get("code")==code_identity(args.repo_root),
            f.get("protocol")==verify_protocol(), f.get("manifest")==sha(OLD/"manifests/hashes.json"),
            f.get("solver")==sha(args.repo_root/"utils/metrics.py"),
            f.get("config")==digest(spec["configs"]["p4_v2"]),
            f.get("checkpoint")==model["sha256"]==sha(Path(model["path"])),
            f.get("gate")==sha(report/"gate_receipt.json"), sha(args.weights)==spec["weights_sha"])
    if not all(checks):
        raise PermissionError("sealed identity or evidence changed since freeze")
