"""Driver and allocator telemetry for the two exclusive-device budget arms."""
import os

from experiments.ccs_slim_v2.common import write
from experiments.ccs_slim_v2.training.vram_probe import GIB, Guard
from experiments.lowtex_pro5000_hr_aug.training.runtime import MemoryPressure, smi
from capacity_study import ALLOCATOR_LIMITS, HEADROOM, allocator_target


class OtherComputeProcess(MemoryPressure):
    pass


class CapacityGuard(Guard):
    def __init__(self, cap, path):
        self.reserved_limit = ALLOCATOR_LIMITS[cap]
        self.foreign_pids = set()
        self.samples = 0
        self.violation = None
        super().__init__(cap, path)

    def poll(self):
        with self.mutex:
            cuda = self.torch.cuda
            free = cuda.mem_get_info(0)[0] / GIB
            rows = smi("compute-apps", "gpu_uuid,pid,used_gpu_memory")
            rows = [row for row in rows if row[0] == self.uuid]
            self.foreign_pids.update(int(row[1]) for row in rows if int(row[1]) != os.getpid())
            if self.foreign_pids:
                raise OtherComputeProcess(f"other compute processes {sorted(self.foreign_pids)}")
            if not rows:
                raise MemoryPressure("driver process memory unavailable")
            own = max(float(row[2]) / 1024 for row in rows)
            reserved = cuda.memory_reserved() / GIB
            target = allocator_target(self.cap, free, own, reserved)
            self.minimum = min(self.minimum, free)
            self.peak = max(self.peak, own)
            self.peak_reserved = max(self.peak_reserved, cuda.max_memory_reserved() / GIB)
            self.peak_allocated = max(self.peak_allocated, cuda.max_memory_allocated() / GIB)
            self.samples += 1
            self.last = dict(uuid=self.uuid, name=self.name, pid=os.getpid(), cap_gib=self.cap,
                             allocator_limit_gib=self.reserved_limit, required_free_gib=HEADROOM,
                             free_gib=free, min_free_gib=self.minimum, target_gib=target,
                             process_gib=own, peak_process_gib=self.peak, reserved_gib=self.peak_reserved,
                             current_reserved_gib=reserved, allocated_gib=self.peak_allocated,
                             exclusive_samples=self.samples, foreign_compute_seen=False)
            write(self.path, self.last)
            if self.minimum < HEADROOM or self.peak > self.cap or self.peak_reserved > self.reserved_limit:
                self.violation = f"memory limit exceeded: {self.last}"
                raise MemoryPressure(self.violation)
            if target <= 0 or reserved > target:
                raise MemoryPressure(f"insufficient room for existing allocator reservation: {self.last}")
            cuda.set_per_process_memory_fraction(min(1., target / self.total), device=0)

    def check(self):
        if self.foreign_pids:
            raise OtherComputeProcess(f"other compute processes {sorted(self.foreign_pids)}")
        if self.error:
            raise MemoryPressure(self.error)
        free = self.torch.cuda.mem_get_info(0)[0] / GIB
        with self.mutex:
            self.minimum = min(self.minimum, free)
        if free < HEADROOM:
            self.violation = f"whole-device free memory {free:.3f} GiB below {HEADROOM:g} GiB"
            raise MemoryPressure(self.violation)

    def snapshot(self):
        memory = super().snapshot()
        with self.mutex:
            return dict(memory, min_free_gib=self.minimum, exclusive_samples=self.samples,
                        foreign_compute_seen=bool(self.foreign_pids))
