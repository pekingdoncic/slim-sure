"""Isolated native FP16 forwards on preselected development IDs. Only the audit cache is writable."""
import argparse
import gc
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from tqdm import tqdm

from experiments.ccs_slim_v2_diag.diag import native
from experiments.ccs_slim_v2_diag.diag.store import blob
from experiments.ccs_slim_v2_diag.diag.sweep_k_thr import Config
from .common import CACHE, ROOT, Inputs, digest, read, write, sha, pair_key


def pack_plan(plan):
    return {k:float(v) for k,v in vars(plan).items() if isinstance(v,(int,float,np.integer,np.floating))}


def context(inputs):
    science = inputs.run["science"]
    selection = read(inputs.v2/"selection.json")
    ck = {"p4_v2":Path(selection["p4_v2"]["path"]),
          "P2":Path(inputs.freeze["models"]["P2"]["checkpoint"])}
    want = inputs.ident["checkpoint_sha"]
    for name, path in ck.items():
        if sha(path) != want[name]:
            raise ValueError(f"Wrong checkpoint for {name}")
    weights=Path(science["weights"])
    if sha(weights)!=inputs.ident["weights_sha"]:
        raise ValueError("Wrong base matcher weights")
    return SimpleNamespace(run=inputs.run,freeze=inputs.freeze,checkpoints=ck,ck_sha=want,
            weights=weights,data_root=Path(science["data_root"]),texturepoor_root=Path(science["texturepoor_root"]),
            allowed={domain:set(pairs) for domain,pairs in inputs.order.items()})


def forward_run(args):
    inputs = Inputs(args)
    spec = read(args.request)
    strict = args.profile=="deterministic_fp16"
    torch.use_deterministic_algorithms(strict)
    torch.backends.cudnn.benchmark = False
    ctx = context(inputs)
    paths = {}
    rows = {dom:{pair_key(v):v for v in vals} for dom,vals in inputs.rows.items()}
    settings = dict(profile=args.profile,deterministic=torch.are_deterministic_algorithms_enabled(),
        cudnn_deterministic=torch.backends.cudnn.deterministic,benchmark=torch.backends.cudnn.benchmark,
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32,
        workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
        torch=str(torch.__version__),cuda=torch.version.cuda,precision="float16")
    folder=CACHE/"forwards"/digest([spec,settings,inputs.ident["identity"],sha(__file__)])
    folder.mkdir(parents=True,exist_ok=True)
    dataset_hashes=read(inputs.diag/"data_hashes.json")
    config=Config(16,0.1)
    for model_name in ("p4_v2","P2"):
        items=[v for v in spec["pairs"] if v["model"]==model_name]
        if not items:
            continue
        model=native.load_model(ctx,model_name)
        for item in tqdm(items,desc=f"{args.profile} {model_name} x2",mininterval=2):
            dom=item["domain"]
            key=(item["scene"],item["uid"])
            idx=digest([model_name,dom,*key])
            commit=folder/(idx+".json")
            files=[folder/(idx+f".{n}.npz") for n in (1,2)]
            valid=commit.exists() and all(f.is_file() for f in files)
            if valid:
                saved=read(commit)
                valid=saved.get("hashes")==[sha(f) for f in files]
            if not valid:
                row=rows[dom][key]
                # Verify actual accessed development images against the frozen diagnosis hashes.
                if dom=="tp":
                    for side in (0,1):
                        image=ctx.texturepoor_root.joinpath(*Path(row[f"image{side}"]).parts[-4:]).resolve()
                        if sha(image)!=dataset_hashes[str(image)]:
                            raise ValueError(f"Texture-Poor development image changed: {image}")
                else:
                    from experiments.lowtex_pro5000_hr_aug.data.dataset_adapter import index_path,metadata,resolve_image
                    index=index_path(ctx.data_root,row["index"]).resolve()
                    if sha(index)!=dataset_hashes[str(index)]:
                        raise ValueError(f"Development index changed: {index}")
                    meta=metadata(index)
                    for ix in row["frame_indices"]:
                        for name in ("image_paths","depth_paths"):
                            f=resolve_image(ctx.data_root/"train",meta[name][ix]).resolve()
                            if sha(f)!=dataset_hashes[str(f)]:
                                raise ValueError(f"Development data changed: {f}")
                batch,meta=native.load_pair(ctx,dom,row,geometry=True)
                with torch.no_grad():
                    for f in files:
                        result=native.forward(model,batch,dom=="md",config)
                        ar=native.extract(result,meta)
                        blob(f,{k:ar[k] for k in ("p","q","score")})
                        del result,ar
                write(commit,dict(meta=native.serialize_meta(meta),plans=[pack_plan(p) for p in meta["plans"]],
                                 hashes=[sha(f) for f in files],checkpoint=ctx.ck_sha[model_name]))
                del batch
            paths[idx]=dict(item=item,files=[str(f) for f in files],receipt=str(commit))
        del model
        gc.collect()
        torch.cuda.empty_cache()
    write(args.result,dict(settings=settings,paths=paths))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for flag in ("diag-run-dir","v2-run-dir","v1-run-dir","request","result"):
        parser.add_argument("--"+flag,type=Path,required=True)
    parser.add_argument("--profile",choices=["deterministic_fp16","default_fp16"],required=True)
    from .isolate import restrict_writes
    restrict_writes(CACHE.parent, devices=True, cuda_threads="self")
    forward_run(parser.parse_args())
