from copy import deepcopy
import pytest
from access_policy import Access, PLAN, registered, require_plan, root_choice
from common import BASE, config, safe_name
from planning import matrix
from server_guard import check_identity

def test_host_rejection():
    for host,os,release in [("dev","Linux","6.8"),("ai-px","Windows","10"),("ai-px","Linux","microsoft-wsl2")]:
        with pytest.raises(PermissionError): check_identity(os,host,release,"ai-px")

def test_scope_before_open(monkeypatch):
    scope=Access()
    selected=scope.manifest["rows"]
    for field,value in (("split","tp_dev"),("dataset","sn"),("scene","9999"),("id","fake"),("paths",["../x","q"])):
        bad=dict(selected[0],**{field:value})
        with monkeypatch.context() as m:
            m.setattr(type(BASE),"open",lambda *a,**k:pytest.fail("opened rejected path"))
            with pytest.raises(PermissionError): scope.select([selected[1],bad])
            with pytest.raises(PermissionError): scope.images(bad)
    for plan in ("anchors_dev","tp_dev","p0"): 
        with pytest.raises(PermissionError): require_plan(plan)

def test_symlink_and_names(tmp_path):
    (tmp_path/"link").symlink_to(tmp_path.parent,target_is_directory=True)
    for candidate in ("link/x","../x","/root","foo//x","a/./b"):
        with pytest.raises(PermissionError): registered(tmp_path,candidate)
    for value in ("../run",".","a/b","a..b"):
        with pytest.raises(PermissionError): safe_name(value)

def test_root_precedence(tmp_path):
    local={"roots":{"data":"a"},"approved_roots":{"data":["b","c"]}}
    assert root_choice("data",None,{}, {},tmp_path)==tmp_path/"data"
    assert root_choice("data",None,{},local,tmp_path)==tmp_path/"a"
    assert root_choice("data",None,{"LFM_DATA_ROOT":"b"},local,tmp_path)==tmp_path/"b"
    assert root_choice("data","c",{"LFM_DATA_ROOT":"b"},local,tmp_path)==tmp_path/"c"
    with pytest.raises(PermissionError): root_choice("data","sealed",{},local,tmp_path)

def test_exact_matrix():
    rows,p0=matrix()
    by_group={k:{(r["method"],r["dataset"]) for r in p0 if r["group"]==k} for k in ("anchor","external","ocv","ours")}
    expected={"Efficient LoFTR Full":"tp eth","JamMa":"tp eth inloc","EDM":"tp eth","SLiM":"tp eth aachen inloc","SURE":"tp eth aachen inloc"}
    assert by_group["external"]=={(m,k) for m,s in expected.items() for k in s.split()}
    assert by_group["ocv"]=={("JamMa","md"),("JamMa","sn"),("SURE","md")}
    assert by_group["anchor"]=={("LoFTR","tp"),("LoFTR","eth"),("Efficient LoFTR Full","md"),("Efficient LoFTR Full","aachen"),("Efficient LoFTR Full","inloc")}
    assert by_group["ours"]=={("Ours",ds) for ds in "md sn hp tp eth aachen inloc".split()}
    assert len(rows)==105 and all(r["execution"]=="NOT_RUN" for r in rows)
    lit=config("literature_results")["records"]
    assert all(not r["eligible_for_ranking"] for r in lit)
    assert sorted(r["raw_scores"][0] for r in lit if "CONFLICT" in r["notes"])==[7.1,43.46]
