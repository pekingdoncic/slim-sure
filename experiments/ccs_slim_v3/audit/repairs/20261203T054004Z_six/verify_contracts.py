"""Repeat the six pre-repair counterexamples against the server's original Smoke run."""
import importlib.util
import json
import shutil
import tempfile
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from experiments.ccs_slim_v2.models.matcher import EdgeBudgetError
from experiments.ccs_slim_v2_diag.diag.protocol import read,write
from experiments.ccs_slim_v3.audit import verify_delivery
from experiments.ccs_slim_v3.evaluation import development
from experiments.ccs_slim_v3.evaluation.baselines import seal_tree,unified
from experiments.ccs_slim_v3.training import vram_probe
from experiments.ccs_slim_v3.training.options import options

out=Path(__file__).resolve().parent
old=Path("experiments/ccs_slim_v3/audit/reviews/20261203T051621Z_prompt")/"contract_probes.py"
spec=importlib.util.spec_from_file_location("original_server_probes",old)
probe=importlib.util.module_from_spec(spec);spec.loader.exec_module(probe)
r=probe.run;ids=read(r/"identity.json");base=read(r/"active_execution.json")["details"]["base"]
cfg=read(r/"resolved_config.json");checks={}
checks["baseline"]=probe.historical_config_cache()
assert checks["baseline"]["conforms"]
with tempfile.TemporaryDirectory(dir=out) as tmp:
    dest=Path(tmp)
    folder=dest/"run/eval_baselines_unified/P4_v2/speed"
    shutil.copytree(r/"eval_baselines_unified/P4_v2/speed",folder)
    stage=read(r/"eval_baselines_unified/stage.json")["P4_v2/speed"]
    real=read(folder/"perf.json")
    rows={d:[dict(scene=s,pair_id=u) for s,u in pairs] for d,pairs in base["samples"].items()}
    context=SimpleNamespace(base=base,ck_sha=base["checkpoint"],scope="smoke",folder=dest/"run",cohorts=rows,
                            run=read(Path(cfg["arguments"]["v2_report"])/"run.json"))
    checks["baseline"]["resealed_bad_speed"]={}
    for kind in ("device","warmup","coverage","median"):
        fake=deepcopy(real)
        if kind=="device":fake["settings"]["gpu"]["uuid"]="other"
        if kind=="warmup":fake["settings"]["warm"]+=1
        if kind=="coverage":fake["settings"]["ids"].pop()
        if kind=="median":fake["clean"]["median_ms"]+=1000
        write(folder/"perf.json",fake)
        seal_tree(folder,stage["identity"])
        with patch("experiments.ccs_slim_v3.evaluation.baselines.EXP",dest/"isolated_cache"):
            rejected=unified(context,SimpleNamespace(skip_baseline_reval=True),None)["P4_v2/speed"]["status"]
        assert rejected=="SKIPPED_NO_MATCHING_CACHE",kind
        checks["baseline"]["resealed_bad_speed"][kind]=rejected

checks["report"]=probe.mixed_group_report()
assert checks["report"]["conforms"] and "different group or checkpoint" in checks["report"]["rejection"],checks["report"]
with tempfile.TemporaryDirectory(dir=out) as tmp:
    a=r/"groups/fixed8/R1216";b=r/"groups/adaptive/R1216"
    dest=Path(tmp)
    for p in a.iterdir():
        src=b/p.name if p.name=="speed" else p
        (dest/p.name).symlink_to(src,target_is_directory=src.is_dir())
    try:probe.reports.group_evidence(dest,"fixed8",cfg["groups"]["fixed8"],ids["identity"],base)
    except ValueError as exc:
        assert "timing belongs to a different" in str(exc)
        checks["report"]["speed_only_rejection"]=str(exc)
    else:raise AssertionError("B timing accepted as A")
checks["coverage"]={}
for kind,exc in (("edge",EdgeBudgetError("one",27000001,24000001,24000000)),("input",FileNotFoundError("controlled missing image"))):
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        folder=Path(tmp)
        ctx=SimpleNamespace(cohorts={"md":[dict(scene="s",pair_id=i) for i in ("one","two")]},scope="smoke")
        def pair(*args):
            if args[5]["pair_id"]=="one":raise exc
            return dict(pair_id="two",scene_id="s",solver_status="insufficient_matches",n_matches=0,pose_error=None)
        with patch.object(development,"pair_outputs",side_effect=pair):
            try:development.evaluate(ctx,SimpleNamespace(tqdm_refresh=60),SimpleNamespace(eval=lambda:None),"test",1216,folder,"key",None,domains=("md",))
            except (OSError,RuntimeError):pass
            else:raise AssertionError("partial evaluation was accepted")
        ledger=read(folder/"pair_coverage.json")
        assert [x["pair_id"] for x in ledger["pairs"]]==["one","two"]
        expected=["edge_budget_exceeded","pending"] if kind=="edge" else ["input_error","insufficient_matches"]
        assert [x["status"] for x in ledger["pairs"]]==expected
        assert ledger["status"]=="incomplete" and not (folder/"eval.json").exists()
        checks["coverage"][kind]=ledger
checks["short"]=probe.short_gate()
assert checks["short"]["conforms"] and checks["short"]["decision"]=="REFERENCE_ONLY"
replay_path=r/"engineering_replay/step11_equal_micro.json"
checks["replay"]={}
for name in ("state","optimizer"):
    bad=deepcopy(read(replay_path));bad[name].update(max_abs=1000.,relative_l2=1.)
    def fake_read(p):
        return bad if Path(p)==replay_path else read(p)
    with patch.object(verify_delivery,"read",side_effect=fake_read),patch.object(verify_delivery,"write",side_effect=AssertionError("unexpected write")):
        try:verify_delivery.main(r)
        except ValueError as exc:
            assert str(exc).startswith("replay "+name)
            checks["replay"][name]=str(exc)
        else:raise AssertionError("bad replay accepted")
checks["replay"]["actual_r1024"]=read(out/"rru_boundary.json")
a=options(["--vram-cap-gib","4"])
expected=vram_probe.estimate(a,1024,2)
with patch.object(vram_probe,"free_gib",return_value=69.),patch.object(vram_probe.time,"sleep",side_effect=AssertionError("unbounded wait")):
    try:vram_probe.wait_for_capacity(expected,a.vram_cap_gib)
    except ValueError as exc:
        assert "cannot fit" in str(exc)
        checks["cap"]=dict(cap=4,estimated_gib=expected,free_gib=69,immediate_rejection=str(exc))
    else:raise AssertionError("impossible cap accepted")
write(out/"contract_after.json",dict(status="PASS",checks=checks))
print("verified six contract regressions")
