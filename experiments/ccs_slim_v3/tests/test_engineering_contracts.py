from types import SimpleNamespace

import pytest

from experiments.ccs_slim_v2.models.matcher import EdgeBudgetError
from experiments.ccs_slim_v2_diag.diag.protocol import read
from experiments.ccs_slim_v3.audit.check_step_replay import validate_replay
from experiments.ccs_slim_v3.evaluation import development
from experiments.ccs_slim_v3.evaluation.baselines import baseline_key
from experiments.ccs_slim_v3.training import vram_probe


def test_baseline_keys_bind_historical_config_and_timing():
    base = dict(cohort="smoke", checkpoint={"p4_v2": "weights"}, samples={"md": [["s","a"],["s","b"]]},
                hardware={"uuid":"gpu"}, forward={"precision":"fp16"}, solver_protocol=[66,.5])
    for task in ("development", "speed"):
        def key(protocol, k):
            return baseline_key(protocol, "P4_v2", task, {"router_topk":k})
        original = key(base, 16)
        assert original != key(base, 8)
        assert original != key(dict(base, solver_protocol=[65,.5]), 16)
        assert original != key(dict(base, samples={"md":[["s","a"]]}), 16)
        assert original != key(dict(base, hardware={"uuid":"other"}), 16)


def test_impossible_cap_and_temporary_shared_pressure(monkeypatch):
    sleeps = []
    free = iter([14.,70.])
    monkeypatch.setattr(vram_probe, "free_gib", lambda: next(free))
    monkeypatch.setattr(vram_probe.time, "sleep", sleeps.append)
    with pytest.raises(ValueError, match="cannot fit"):
        vram_probe.wait_for_capacity(7.9, 4.)
    with pytest.raises(ValueError, match="cannot fit"):
        vram_probe.wait_for_capacity(40.1, 44.)
    assert not sleeps
    vram_probe.wait_for_capacity(8.,44.)
    assert sleeps == [30]


def test_replay_rejects_each_invalid_metric():
    stats = dict(max_abs=0., relative_l2=0., elements=12, unequal_elements=0)
    valid = dict(state=stats, optimizer=stats)
    validate_replay(valid)
    for part in valid:
        for metric in ("max_abs", "relative_l2"):
            for value in (1., float("nan"), float("inf")):
                with pytest.raises(ValueError, match=metric):
                    validate_replay(dict(valid, **{part:dict(stats, **{metric:value})}))


def test_first_adamw_step_does_not_relax_other_parameters():
    stats=dict(max_abs=0.,relative_l2=0.,elements=10,unequal_elements=0)
    boundary=dict(total=20,lr=1.9e-5,backbone_max_abs=3.7e-5,existing_max_abs=1e-7)
    record=dict(step=4,state=dict(stats,max_abs=3.7e-5),optimizer=stats,first_backbone_update=boundary)
    validate_replay(record)
    for bad in (dict(existing_max_abs=3e-5),dict(backbone_max_abs=.01),dict(lr=1),dict(total=2000)):
        with pytest.raises(ValueError):
            validate_replay(dict(record,first_backbone_update=dict(boundary,**bad)))
    with pytest.raises(ValueError):
        validate_replay(dict(record,optimizer=dict(stats,relative_l2=.001)))


@pytest.mark.parametrize("fault", ["edge_budget","missing","runtime"])
def test_development_error_coverage_and_retry(tmp_path, monkeypatch, fault):
    ids = ["first", "second", "third"]
    ctx = SimpleNamespace(cohorts={"md":[dict(scene="s",pair_id=i) for i in ids]},scope="smoke")
    args, model = SimpleNamespace(tqdm_refresh=60), SimpleNamespace(eval=lambda:None)
    visited=[]
    def pair(ctx,a,model,label,domain,r,*rest):
        pair_id = r["pair_id"]
        visited.append(pair_id)
        if pair_id=="second":
            if fault=="edge_budget":
                raise EdgeBudgetError(pair_id, 25_000_000, 24_000_001, 24_000_000)
            if fault=="missing":
                raise FileNotFoundError("missing image")
            if fault=="runtime":
                raise RuntimeError("controlled implementation fault")
        return dict(scene_id="s",pair_id=pair_id,n_matches=0,pose_error=None,solver_status="insufficient_matches")
    monkeypatch.setattr(development,"pair_outputs",pair)
    def evaluate():
        return development.evaluate(ctx,args,model,"A",1216,tmp_path,"eval-key",None,domains=("md",))
    with pytest.raises((RuntimeError,OSError)):
        evaluate()
    record=read(tmp_path/"pair_coverage.json")
    assert record["status"]=="incomplete" and record["expected"]==len(ids)
    assert [r["pair_id"] for r in record["pairs"]]==ids
    statuses=[r["status"] for r in record["pairs"]]
    if fault=="missing":
        assert visited==ids and statuses==["insufficient_matches","input_error","insufficient_matches"]
    else:
        expected="edge_budget_exceeded" if fault=="edge_budget" else "implementation_error"
        assert visited==ids[:2] and statuses==["insufficient_matches",expected,"pending"]
        if fault=="edge_budget":
            assert record["pairs"][1]["route"]["deduplicated_edges"]==24_000_001
    assert not (tmp_path/"eval.json").exists()
    fault=None
    result=evaluate()
    assert result["result"]["md"]["complete"] and result["result"]["md"]["failures"]==len(ids)
    assert read(tmp_path/"pair_coverage.json")["status"]=="complete"
