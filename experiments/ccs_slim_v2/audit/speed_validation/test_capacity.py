"""CPU-only regressions for GPU budgeting, selective scheduling and paired reporting."""
import copy
import fcntl
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import capacity_study as cap
import capacity_report as report
import driver
import study


class Budget(unittest.TestCase):
    def test_allocator_and_driver_are_separate_limits(self):
        from experiments.ccs_slim_v2.training.vram_probe import envelope
        for free,own,reserved in [(71.,.5,0.),(14.,44.,40.),(13.,38.,34.),(9.,21.,19.),(10.,1.,3.)]:
            self.assertEqual(cap.allocator_target(44,free,own,reserved),envelope(44,free,own,reserved))
        self.assertEqual(cap.allocator_target(60,70,1,0),56)
        self.assertEqual(cap.allocator_target(60,13,48,45),48)
        self.assertEqual(cap.allocator_target(60,60,9,2),52)
        self.assertEqual(cap.allocator_target(60,70,9,2),53)
        for bad in [(72,70,0,0),(60,-1,0,0),(60,float("nan"),0,0)]:
            with self.assertRaises(ValueError):
                cap.allocator_target(*bad)

    def test_guard_uses_true_high_budget_and_detects_contention_and_low_free(self):
        import torch
        import capacity_guard as cg
        import experiments.ccs_slim_v2.training.vram_probe as base
        self.assertFalse(torch.cuda.is_available())
        gib=base.GIB
        class FakeCuda:
            free=70.; reserved=0.; peak_reserved=0.; fraction=None
            def is_available(self): return True
            def device_count(self): return 1
            def get_device_properties(self,_): return SimpleNamespace(total_memory=72*gib,uuid="GPU-test")
            def mem_get_info(self,_): return int(self.free*gib),72*gib
            def memory_reserved(self): return int(self.reserved*gib)
            def max_memory_reserved(self): return int(self.peak_reserved*gib)
            def max_memory_allocated(self): return int(self.peak_reserved*gib)
            def set_per_process_memory_fraction(self,fraction,device): self.fraction=fraction
        cuda=FakeCuda()
        rows=[["GPU-test",str(os.getpid()),"1024"]]
        def smi(q,fields):
            return [["0","GPU-test","fixture"]] if q=="gpu" else rows
        with tempfile.TemporaryDirectory() as tmp,patch.object(torch,"cuda",cuda),patch.object(base,"smi",smi),patch.object(cg,"smi",smi):
            g=cg.CapacityGuard(60,Path(tmp)/"mem.json")
            try:
                self.assertAlmostEqual(cuda.fraction,56/72)
                cuda.free=18;cuda.reserved=cuda.peak_reserved=50;rows[0][2]=str(52*1024)
                g.poll()
                self.assertEqual(g.snapshot()["reserved_gib"],50)
                self.assertEqual(g.last["cap_gib"],60)
                cuda.free=9.9
                with self.assertRaisesRegex(cg.MemoryPressure,"below"):
                    g.check()
                self.assertLess(g.minimum,10)
            finally: g.close()
            cuda.free=70;cuda.reserved=cuda.peak_reserved=0;rows[0][2]="1024"
            g=cg.CapacityGuard(44,Path(tmp)/"mem2.json")
            try:
                self.assertAlmostEqual(cuda.fraction,40/72)
                rows.append(["GPU-test",str(os.getpid()+1),"300"])
                with self.assertRaises(cg.OtherComputeProcess):g.poll()
                with self.assertRaises(cg.OtherComputeProcess):g.check()
            finally: g.close()
            rows.pop()
            g=cg.CapacityGuard(60,Path(tmp)/"mem3.json")
            try:
                rows[0][2]=str(61*1024);cuda.free=11
                with self.assertRaisesRegex(cg.MemoryPressure,"exceeded"):g.poll()
                self.assertEqual(g.last["peak_process_gib"],61)
            finally:g.close()

    def test_priority_and_parallel_leases(self):
        with patch.object(cap,"gate",return_value="formal RUNNING"),patch.object(cap,"other_compute_pids") as query:
            self.assertIn("RUNNING",cap.exclusive_blocker())
            query.assert_not_called()
        with patch.object(cap,"gate",return_value=None),patch.object(cap,"other_compute_pids",return_value={123}):
            self.assertIn("123",cap.exclusive_blocker(321))
        with patch.object(cap,"gate",return_value=None),patch.object(cap,"other_compute_pids",return_value=set()),patch.object(cap.subprocess,"run",return_value=SimpleNamespace(stdout="9500")):
            self.assertIn("headroom",cap.exclusive_blocker())
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"prior.lock"
            with p.open("a") as a,p.open("rb") as b:
                fcntl.flock(a,fcntl.LOCK_EX)
                self.assertFalse(cap.take_shared_prior_lease(b))
                fcntl.flock(a,fcntl.LOCK_UN)
                self.assertTrue(cap.take_shared_prior_lease(b))
                with self.assertRaises(BlockingIOError): fcntl.flock(a,fcntl.LOCK_EX|fcntl.LOCK_NB)

    def test_plan_balances_budgets_order_and_samples(self):
        plan=list(cap.plan())
        self.assertEqual(len(set(plan)),32)
        self.assertEqual(len({cap.arm_dir(*row) for row in plan}),32)
        for model in study.MODELS:
            seq=[[cap.CASES[k] for m,s,k,r in plan if m==model and r==rep] for rep in (1,2)]
            self.assertEqual(seq[0],seq[1][::-1])
            for i in range(0,len(seq[0]),2):
                a,b=seq[0][i:i+2]
                self.assertEqual({a[0],b[0]},{44,60});self.assertEqual(a[1:],b[1:])
        self.assertEqual(len(list(study.plan())),32)


def fixture(model,mode,micro,capg,rep,seconds=5.0):
    base=5000;end=5023
    data=dict(model=model,side=1216,case=f"g{capg}_b{micro}_{mode}",repeat=rep,micro=micro,variant=mode,
              start=base,end=end,first_position=base*16,last_position=end*16-1,effective=16,accumulation=16//micro,
              process_cap_gib=capg,allocator_limit_gib=cap.ALLOCATOR_LIMITS[capg],required_free_gib=10,
              warmup=3,measured=20,status="PASS",precision="bfloat16",device="fixture",torch_version="fixture",
              seconds=[seconds]*20,losses=[1.]*23,gradient_norms=[2.]*23,code="c",diagnostic_code="d",
              capacity_code="k",sample_order_sha="same",checkpoint_sha=model,
              memory=dict(uuid="GPU-test",cap_gib=capg,allocator_limit_gib=cap.ALLOCATOR_LIMITS[capg],
                          required_free_gib=10,min_free_gib=15.5,peak_process_gib=35,reserved_gib=33,
                          foreign_compute_seen=False,exclusive_samples=22))
    return data


def put(data):
    d=cap.arm_dir(data["model"],data["side"],data["case"],data["repeat"])
    study.write(d/"attempt_01/result.json",data)
    study.write(d/"outcome.json",dict(attempt="attempt_01",status=data["status"],exit_code=0 if data["status"]=="PASS" else 75))


class Reporting(unittest.TestCase):
    def test_matched_speedups_oom_and_holdout(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(cap,"OUT",Path(tmp)):
            for model,side,case,rep in cap.plan():
                capg,micro,mode=cap.CASES[case]
                secs={(44,4,"full"):(6.,7.),(44,4,"selective"):(5.,6.),
                      (60,4,"full"):(6.,7.),(60,4,"selective"):(5.,5.9),
                      (60,8,"full"):(4.5,5.),(60,8,"selective"):(4.,4.5)}.get((capg,micro,mode),(9.,9.))[rep-1]
                data=fixture(model,mode,micro,capg,rep,secs)
                if capg==44 and micro==8: data.update(status="RESOURCE_PRESSURE",error="fixture OOM")
                put(data)
            all_results=report.render()
            for result in all_results["models"].values():
                winner=result["best_per_budget"]
                self.assertEqual(winner["selected_on_first_repeat"],{"44":"b4_selective","60":"b8_selective"})
                self.assertAlmostEqual(winner["speed_ratio"],6/4.5)
                self.assertEqual(result["profiles"]["b8_full"]["paired"][0]["status"],"UNAVAILABLE")
                self.assertEqual(result["profiles"]["b4_full"]["paired"][1]["speed_ratio"],1)
            data=fixture("p4_v2","selective",8,60,2);data["sample_order_sha"]="wrong";put(data)
            self.assertEqual(report.render()["models"]["p4_v2"]["best_per_budget"]["status"],"MISMATCH")
            data["memory"]["min_free_gib"]=9.99;put(data)
            self.assertEqual(report.collect("p4_v2","selective",8,60,2)["status"],"INVALID_RECEIPT")
            data["memory"]["min_free_gib"]=11;data["memory"]["foreign_compute_seen"]=True;put(data)
            self.assertEqual(report.collect("p4_v2","selective",8,60,2)["status"],"INVALID_RECEIPT")

    def test_isolated_queue_uses_own_worker_paths_and_existing_outcomes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            key=("p3_v2",1216,"fixture",1)
            def directory(*unused):return root/"arm"
            script=root/"worker.py"
            script.write_text("import json,sys\nfrom pathlib import Path\nd=Path(__file__).parent/'arm'/('attempt_%02d'%int(sys.argv[-1]));d.mkdir();(d/'result.json').write_text(json.dumps({'status':'PASS'}))\n")
            events=[]
            q=driver.ArmQueue(root,script,directory,lambda:events.append("wait"),lambda pid:None,lambda:events.append("render"))
            with (root/"lease").open("a") as lease,(root/"prior").open("a") as prior:
                for _ in range(2):
                    driver.run_arm(*key,lease_fd=lease.fileno(),queue=q,extra_fds=(prior.fileno(),))
            self.assertEqual(events,["wait","render"])
            self.assertEqual(study.read(root/"arm/outcome.json")["status"],"PASS")
            self.assertTrue((root/".cache/tmp").is_dir())


if __name__=="__main__":unittest.main()
