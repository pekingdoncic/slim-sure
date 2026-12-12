"""Frozen image lists for DF-SfM bags/scenes and hloc published retrieval."""
import csv
import itertools
from collections import Counter,defaultdict
from pathlib import Path
from PIL import Image
from common import BASE,ROOT,digest,dump,inside,read_json,sha
from access_policy import registered,relative
from eval_pipelines.fixed8_inputs import AUDIT,ASSETS

SCENES="1000 1002 1003 1005 1006 1007 1008 1010 1014 1021 1024 1025 1027 1030".split()
ETH_SCENES="courtyard delivery_area electro facade kicker meadow office pipes playground relief relief_2 terrace terrains".split()
NAMES={"eth":"eth3d","tp":"TexturePoorSfM_dataset","aachen":"aachen_v1.1","inloc":"inloc"}
PAIR_SHA={"pairs/inloc/pairs-query-netvlad40.txt":"f77e93a063aeff9501defc246f287508ce06af31c3afa292067222f8ec21797f","pairs/aachen_v1.1/pairs-query-netvlad50.txt":"65436d876f4b2edd10629b3a97f33ad60651c60ed715219b96089832088a050c","pairs/aachen_v1.1/pairs-db-covis20.txt":"07b0a626a2350478494ff2e487f1936be90b8be1b0ec574903b8d3a6de006416"}

def dataset_root(domain):
    name=NAMES[domain]; root=(ROOT/"data"/name).resolve(strict=True)
    expect=Path("/data/gpudev02/lfmDataset")/name if domain in ("eth","inloc") else ROOT/"data"/name
    if root!=expect:raise PermissionError("unregistered data mapping "+str(root))
    return root

def datafile(domain,name):
    return registered(dataset_root(domain),relative(name))

def pair_file(name):
    p=inside(ASSETS/name)
    if sha(p)!=PAIR_SHA[name]: raise ValueError("retrieval file identity differs: "+name)
    return p

def paths_from(p):
    for line in p.read_text().splitlines():
        a,b=line.split()
        yield relative(a),relative(b)

def freeze(out,domain):
    rows=[];meta={};registry={};units=[];ordinals={}
    def inspect(name):
        if name not in registry:
            p=datafile(domain,name)
            with Image.open(p) as im:
                w,h=im.size
                if im.getexif().get(274,1) in (5,6,7,8):w,h=h,w
            registry[name]=dict(wh=[w,h],sha256=sha(p))
        return registry[name]
    def add_pair(a,b,scene,stage):
        if a==b:raise ValueError("self-pair")
        key=(a,b)
        if key in ordinals:return ordinals[key]
        pa,pb=inspect(a),inspect(b);n=len(rows);ordinals[key]=n
        rows.append(dict(id=digest([a,b]),ordinal=n,paths=[a,b],wh=[pa["wh"],pb["wh"]],dataset=domain,split="test",scene=scene,direction="0to1",stage=stage))
        return n
    if domain=="tp":
        canonical={};raw_total=0
        for scene in SCENES:
            for size in (5,10,20):
                for i in range(20):
                    bag=f"{size}bag{i:03d}";folder=f"{scene}/{bag}/images"
                    directories=datafile(domain,folder)
                    names=[str(f.relative_to(dataset_root(domain))) for f in sorted(directories.glob("*.png"))]
                    if len(names)!=size:raise ValueError(scene+"/"+bag+" cardinality")
                    mapping={}
                    for path in names:
                        info=inspect(path); ckey=(scene,Path(path).name,info["sha256"],tuple(info["wh"]))
                        mapped=canonical.setdefault(ckey,path);mapping[path]=mapped
                    edge_ordinals=[add_pair(mapping[a],mapping[b],scene,"bag") for a,b in itertools.combinations(names,2)]
                    raw_total+=len(edge_ordinals)
                    units.append(dict(scene=scene,bag=bag,images=names,canonical=mapping,pair_ordinals=edge_ordinals))
        if len(units)!=840 or raw_total!=68600:raise ValueError("formal bag schedule")
        meta=dict(formal_bags=len(units),exhaustive_requested_pair_occurrences=raw_total,canonical_frames=len(canonical),reuse_rule="same scene, frame name, SHA-256, size, and ordered endpoints")
    elif domain=="eth":
        totals=0
        for s in ETH_SCENES:
            folder=datafile(domain,s+"/images/dslr_images_undistorted")
            names=[str(p.relative_to(dataset_root(domain))) for p in sorted(folder.iterdir()) if p.suffix.lower() in (".jpg",".jpeg")]
            edges=[add_pair(a,b,s,"scan") for a,b in itertools.combinations(names,2)]
            units.append(dict(scene=s,images=names,pair_ordinals=edges));totals+=len(names)
        if totals!=454 or len(units)!=13:raise ValueError("ETH3D scene schedule")
        meta=dict(images=totals,public_scenes=len(units),strategy="exhaustive undistorted DSLR images")
    elif domain=="inloc":
        f=pair_file("pairs/inloc/pairs-query-netvlad40.txt"); qmap=defaultdict(list)
        supported={str(p.relative_to(dataset_root(domain))) for p in datafile(domain,"query/iphone7").glob("*.JPG")}
        for a,b in paths_from(f):
            if a not in supported or not b.startswith("database/cutouts/"):raise ValueError("unregistered InLoc pair")
            qmap[a].append((b,add_pair(a,b,a,"query")))
        if set(qmap)!=supported or len(qmap)!=356 or any(len(v)!=40 or len(set(x[0] for x in v))!=40 for v in qmap.values()):raise ValueError("InLoc top40 coverage")
        units=[dict(query=q,names=[x[0] for x in v],pair_ordinals=[x[1] for x in v]) for q,v in qmap.items()]
        meta=dict(queries=len(units),retrieval_topk=40,retrieval_sha256=sha(f))
    elif domain=="aachen":
        ref=set();qs={}
        with (AUDIT/"aachen_files.csv").open() as fp:
            for r in csv.DictReader(fp):
                if r["status"]!="valid":raise ValueError("previously invalid Aachen input")
                if r["group"]=="Reference":ref.add(r["name"])
                else:qs[r["name"]]=r["group"]
        if (len(ref),Counter(qs.values()))!=(6697,Counter({"Day":824,"Night":191})):raise ValueError("Aachen reference or query coverage")
        prefix="images/images_upright/";seen={}; directed=0
        dbf=pair_file("pairs/aachen_v1.1/pairs-db-covis20.txt"); qf=pair_file("pairs/aachen_v1.1/pairs-query-netvlad50.txt")
        for a,b in paths_from(dbf):
            if a not in ref or b not in ref:raise ValueError("unregistered reference pair")
            directed+=1;key=tuple(sorted((a,b)))
            if key not in seen:seen[key]=add_pair(prefix+a,prefix+b,"database","database")
        queries=defaultdict(list);outside=set()
        for a,b in paths_from(qf):
            if a not in qs:outside.add(a);continue
            if b not in ref:raise ValueError("query retrieval has unknown reference")
            queries[a].append((b,add_pair(prefix+a,prefix+b,qs[a],"query")))
        if set(queries)!=set(qs) or any(len(v)!=50 or len(set(x[0] for x in v))!=50 for v in queries.values()):raise ValueError("Aachen retrieval coverage")
        units=[dict(query=q,split=qs[q],names=[x[0] for x in val],pair_ordinals=[x[1] for x in val]) for q,val in queries.items()]
        meta=dict(queries=len(units),db_raw_directions=directed,db_unique_unordered=len(seen),db_reverse_representation="hloc undirected database edges, first published direction retained",unlisted_extra_queries=len(outside),retrieval_topk=50,query_sha256=sha(qf),db_sha256=sha(dbf))
    else:raise ValueError(domain)
    value=dict(dataset=domain,rows=rows,images=registry,input_errors={},units=units,details=meta)
    p=inside(out/(domain+"_inputs.json"))
    if p.exists() and read_json(p)!=value:raise ValueError("frozen source inventory changed")
    dump(p,value)
    print(domain,len(rows),len(registry),meta,flush=True)
    return value
