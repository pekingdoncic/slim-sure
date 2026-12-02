import copy
import fcntl
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import report
import study


class Controls(unittest.TestCase):
    def test_waits_for_complete_and_released_leases(self):
        with tempfile.TemporaryDirectory() as tmp:
            exp=Path(tmp);formal=exp/"reports/medium/test"
            with patch.multiple(study,EXP=exp,FORMAL=formal):
                for s in ("RUNNING","INCOMPLETE","PAUSED_RESOURCE","INTERRUPTED"):
                    study.write(formal/"run.json",dict(status=s))
                    self.assertIsNotNone(study.gate())
                study.write(formal/"run.json",dict(status="COMPLETE"))
                self.assertIsNone(study.gate())
                for d in (formal,exp/"reports/short/new"):
                    d.mkdir(exist_ok=True,parents=True)
                    with (d/"run.lock").open("a") as lock:
                        fcntl.flock(lock,fcntl.LOCK_EX)
                        self.assertIsNotNone(study.gate())
                    self.assertIsNone(study.gate())

    def test_order_and_isolation(self):
        a=list(study.plan());self.assertEqual(len(set(a)),32)
        self.assertEqual(len({study.arm_dir(*k) for k in a}),32)
        self.assertEqual([k[2] for k in a[:6]],["full","selective","deferred","deferred","selective","full"])
        self.assertEqual((study.WARMUP,study.MEASURE),(3,20))

    def test_comparison_rejects_unmatched_or_failed_arms(self):
        state=dict(status="PASS",checkpoint_sha="same",pair_order_sha="same",effective=16,precision="bfloat16",
                   code="c",diagnostic_code="d",start=5000,end=5023,memory=dict(uuid="u",peak_process_gib=16),
                   losses=[2,1],gradient_norms=[.2,.3],seconds=[4,6])
        arms={(variant,r):(copy.deepcopy(state),Path(".")) for r in (1,2) for variant in ("full","deferred")}
        def result(m,s,v,r): return arms[(v,r)]
        with patch.object(report,"outcome",result):
            for r in (1,2): arms["deferred",r][0]["seconds"]=[2,3]
            x=report.comparison("p3_v2",1024,"deferred")
            self.assertEqual([r["ratio"] for r in x["pairs"]],[2,2])
            arms["deferred",1][0]["pair_order_sha"]="different"
            with self.assertRaisesRegex(ValueError,"unmatched"): report.comparison("p3_v2",1024,"deferred")
            arms["deferred",1][0]["status"]="RESOURCE_PRESSURE"
            self.assertEqual(report.comparison("p3_v2",1024,"deferred")["status"],"RESOURCE_PRESSURE")


if __name__ == "__main__":
    unittest.main()
