"""Optional external repositories evaluate only the development manifest registered for this run."""
import argparse
from pathlib import Path
from types import SimpleNamespace
from experiments.ccs_slim_v2_diag.diag.eval_external_baselines import resolve,evaluate
from experiments.ccs_slim_v2_diag.diag.protocol import read,write,load_cohorts,digest,pair_key


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--inventory",action="store_true")
    for key in ("jamma","sure"):
        for field in ("dir","weights","python","adapter"):parser.add_argument("--"+key+"-"+field)
    a=parser.parse_args();a.skip_external=False
    folder=a.folder.resolve();details=read(folder/"identity.json")["details"];paths=details["path"]
    configs=resolve(a,Path(paths["repo_root"]));scope=details["base"]["cohort"]
    cohorts,hashes=load_cohorts(Path(paths["repo_root"]),scope)
    if hashes!=details["base"]["manifest"] or any([list(pair_key(r)) for r in rows]!=details["base"]["samples"][d] for d,rows in cohorts.items()):
        raise ValueError("external adapter cohort mismatch")
    context=SimpleNamespace(out=folder,external=configs,cohorts=cohorts,texturepoor_root=Path(paths["texturepoor_root"]),
                            identity=digest([details["base"],configs]))
    status={}
    for k in ("jamma","sure"):
        if a.inventory and not configs[k]["reason"]:
            status[k]=dict(status="AVAILABLE",expected=len(cohorts["tp"]),reason="run this entry without --inventory to evaluate")
        else:
            status[k]=evaluate(context,k)
    write(folder/"external_current.json",status)


if __name__=="__main__":main()
