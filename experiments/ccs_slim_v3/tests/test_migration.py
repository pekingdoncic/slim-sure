import csv
import json
from pathlib import Path

from experiments.ccs_slim_v3.evaluation.comparisons import migrations


def test_full_1029_matrix_and_fixed_register(tmp_path):
    old=tmp_path/"old.csv"
    with old.open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["config","scene","pair_id","category"])
        for i in range(100):w.writerow(["k16_t0.1_nall_r1","1029",str(i),"both_fail" if i<93 else "success_le10"])
    def rows(new):
        result={}
        for i in range(100):
            good=i>=93
            if new and i in (0,1,93):good=not good
            r=dict(n_matches=20,epi_n=4,epi_d=20,epi=.2,rotation_error=5 if good else 12,
                   translation_error=5 if good else 12,solver_status="ok")
            for k in ("cov0","cov1","epi_cov0","epi_cov1"):r.update({k:.5,k+"_n":5,k+"_d":10})
            result[("tp","1029",str(i),"0to1")]=r,None
        return result
    mat,geo=migrations(tmp_path,{"adaptive":rows(True),"P4_v2":rows(False)},old,"full")
    for scope,den in (("all_100",100),("old_P4_both_fail_93",93)):
        cells=[r for r in mat if r["cohort"]==scope]
        assert len(cells)==36 and len({(r["reference_class"],r["new_class"]) for r in cells})==36
        assert sum(r["count"] for r in cells)==den
        assert sorted(i for r in cells for i in r["rescued_ids"])==["0","1"]
        assert [i for r in cells for i in r["lost_ids"]]==(["93"] if den==100 else [])
        g=next(r for r in geo if r["cohort"]==scope and r["model"]=="adaptive")
        assert g["final_successes"]==(8 if den==100 else 2) and g["eligible_epi_points"]==4*den
