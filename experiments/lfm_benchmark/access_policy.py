"""Positive, path-bound registration for Stage 0 and the fixed TP development cohort."""
import os
from functools import cached_property
from pathlib import Path, PurePosixPath
from common import BASE, ROOT, config, digest, inside, read_json, sha

POLICY = "STAGE_0_1A_ONLY"
SCENES = ("1012","1026","1029")
HISTORY = "experiments/ccs_slim_tp300_probe/reports/smoke/tp300_smoke_01"
REQUEST = HISTORY + "/S832_request.json"
REQUEST_SHA = "f64a2e6a493cefd2f1bc568db81c1916e4d8293606921d63637b4aa85e62e0b9"
OFFICIAL_SHA = "bdddcf3e673b60a5abf143ebfbc289f3ce821c08bff3f5369b69a49aca55f132"
PLAN = "tp_dev_smoke9"

def relative(value):
    if not isinstance(value,str) or not value or "\\" in value or "\0" in value:
        raise PermissionError("invalid relative path")
    p = PurePosixPath(value)
    if p.is_absolute() or any(v in ("",".","..") for v in value.split("/")):
        raise PermissionError("invalid relative path")
    return str(p)

def registered(base, rel):
    p = Path(base) / relative(rel)
    if p != p.resolve() or not p.is_relative_to(base):
        raise PermissionError("registration redirects outside its canonical location")
    return p

def resolve_root(repo, value):
    value = Path(value).expanduser()
    if ".." in value.parts:
        raise PermissionError("parent traversal in root")
    return (repo / value).resolve()

def root_choice(kind, cli, env, local, repo=ROOT):
    defaults = {"data":"data", "repos":"third_party", "weights":"weights"}
    configured = local.get("roots",{}).get(kind,defaults[kind])
    choice = cli or env.get("LFM_"+kind.upper()+"_ROOT") or configured
    actual = resolve_root(repo,choice)
    if actual not in {resolve_root(repo,x) for x in [configured,*local.get("approved_roots",{}).get(kind,[])]}:
        raise PermissionError(f"unregistered {kind} root")
    return actual

def settings(overrides=None):
    path=inside(BASE/"configs/local.yaml")
    local=config("local") if path.is_file() else {}
    roots={k:root_choice(k,(overrides or {}).get(k),os.environ,local) for k in ("data","repos","weights")}
    return roots,local

def dataset_root(key, roots, local):
    spec=config("datasets")["datasets"][key]
    paths=local.get("datasets",{})
    if key in paths:
        target=resolve_root(ROOT,paths[key])
    else:
        target=registered(roots["data"],spec["subpath"])
    return target

def require_plan(plan):
    if plan != PLAN:
        raise PermissionError(f"{POLICY}: {plan} NOT_RUN")

def freeze():
    source=registered(ROOT,REQUEST)
    if sha(source)!=REQUEST_SHA:
        raise PermissionError("historical nine-pair request digest mismatch")
    doc=read_json(source)
    rows=doc["rows"]
    if len(rows)!=9 or doc["model"]!="S832" or doc["protocol"]!="a8c9ca41a083001a9ee38ba4ae50af42ed7af3887e9ae39650ea39179c0d2278":
        raise PermissionError("unexpected smoke cohort")
    result=[]
    counts={s:0 for s in SCENES}
    for ordinal,r in enumerate(rows):
        scene=str(r["scene"])
        if scene not in counts or counts[scene]>=3 or set(r)!={"scene","pair_id","image0","image1","wh0","wh1"}:
            raise PermissionError("mixed manifest")
        paths=[]
        for side in range(2):
            path=relative(r[f"image{side}"])
            parts=PurePosixPath(path).parts
            if len(parts)!=6 or parts[:3]!=("data","TexturePoorSfM_dataset",scene) or parts[-2]!="images":
                raise PermissionError("scene/path mismatch")
            paths.append("/".join(parts[2:]))
        legacy=r["pair_id"]
        if legacy!="/".join([scene,*[PurePosixPath(p).stem for p in paths]]):
            raise PermissionError("pair direction mismatch")
        result.append(dict(dataset="tp",split=PLAN,scene=scene,id=digest(paths),legacy_id=legacy,
                           paths=paths,wh=[r["wh0"],r["wh1"]],direction="0to1",ordinal=ordinal,
                           scene_ordinal=(0,49,99)[counts[scene]]))
        counts[scene]+=1
    if len({r["id"] for r in result})!=9 or set(counts.values())!={3}:
        raise PermissionError("duplicate or incomplete manifest")
    return dict(policy=POLICY,source=REQUEST,source_sha256=REQUEST_SHA,rows=result,sha256=digest(result))

class Access:
    def __init__(self, overrides=None):
        self.roots,self.local=settings(overrides)
    @cached_property
    def manifest(self):
        return freeze()

    @cached_property
    def pairs(self):
        return {r["id"]:r for r in self.manifest["rows"]}

    def select(self, rows):
        for row in rows:
            if self.pairs.get(row.get("id"))!=row:
                raise PermissionError("unregistered pair, direction, scene, split or path")
        if len({r["id"] for r in rows})!=len(rows):
            raise PermissionError("duplicate instance in smoke selection")
        return rows

    def record(self,action,row):
        journal=os.environ.get("LFM_PAIR_ACCESS_JOURNAL")
        if journal:
            import json
            p=inside(journal)
            if not p.is_relative_to(inside(BASE/"results")) or p.name!="access.jsonl":
                raise PermissionError("invalid access journal")
            with p.open("a") as f:
                f.write(json.dumps(dict(pid=os.getpid(),action=action,id=row["id"],scene=row["scene"],split=row["split"]))+"\n")

    def images(self, row):
        self.select([row])
        self.record("authorized_image_paths",row)
        root=dataset_root("tp",self.roots,self.local)
        return [registered(root,x) for x in row["paths"]]

    def old(self,row,model,suffix,section="raw"):
        self.select([row])
        if model not in ("S832","P8","P16","F8") or suffix not in (".json",".npz") or section not in ("raw","forward"):
            raise PermissionError("unregistered historical artifact")
        self.record("authorized_archive_"+model+suffix,row)
        key=digest([row["scene"],row["legacy_id"],"0to1"])
        return registered(ROOT,f"{HISTORY}/{section}/{model}/{key}{suffix}")

    def aachen_manifest(self,group):
        names={"Day":"queries/day_time_queries_with_intrinsics.txt","Night":"queries/night_time_queries_with_intrinsics.txt",
               "Reference":"3D-models/aachen_v_1_1/images.bin"}
        return registered(dataset_root("aachen",self.roots,self.local),names[group])

    def aachen_image(self,name,allowed):
        if name not in allowed:
            raise PermissionError("unlisted Aachen image")
        base=dataset_root("aachen",self.roots,self.local)
        return registered(base,"images/images_upright/"+relative(name))
