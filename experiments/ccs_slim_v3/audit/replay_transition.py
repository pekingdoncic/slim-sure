"""Re-execute one already committed transition in an isolated directory at the formal microbatch."""
import argparse
import subprocess
import sys
import uuid
from pathlib import Path
from experiments.lowtex_pro5000_hr_aug.utils.run_io import read,write,sha
from .check_step_replay import main as compare


def main(root):
    stage=root/"groups/fixed8/R1216"
    step=read(stage/"updates/000011.json")
    jobs=[read(p) for p in (stage/"formal/attempts").glob("*/job.json")]
    job=next(j for j in jobs if j.get("runtime_revision")==step["runtime_revision"] and j["micro"]==step["micro"])
    d=root/"engineering_replay/rru_saved_equal_micro"
    d.mkdir(parents=True,exist_ok=True)
    source=stage.parent/"R1024"
    link=d/"R1024"
    if not link.exists():link.symlink_to(source,target_is_directory=True)
    if link.resolve()!=source.resolve():raise ValueError("incorrect resume boundary")
    checkpoint=read(source/"last.json")
    if checkpoint["step"]!=10 or checkpoint["cursor"]!=160 or sha(source/checkpoint["path"])!=checkpoint["sha256"]:raise ValueError("wrong Stage 1 commit")
    spec=d/"job.json"
    if not (d/"result.json").exists() or read(d/"result.json").get("status")!="PASS":
        write(spec,dict(job,stage=str(d/"R1216"),report=str(d),end=11,attempt=uuid.uuid4().hex,formal_exposures_added=0))
        subprocess.run([sys.executable,"-m","experiments.ccs_slim_v3.training.worker",str(spec)],check=True)
    compare(root,"rru_saved_equal_micro")


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("folder",type=Path)
    main(parser.parse_args().folder.resolve())
