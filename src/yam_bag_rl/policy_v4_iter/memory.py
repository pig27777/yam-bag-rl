"""Single-device admission and VRAM guard for the measured experiment."""

import csv
import os
import subprocess
from threading import Event, Thread

import torch

from ..policy_v4.dataset import write_json

MIB = 1024**2
LIMIT_MIB = 26*1024
STOP_MIB = LIMIT_MIB-512
BACKGROUND_MAX_MIB = 10*1024
TORCH_CAP_MIB = 8*1024


class MemoryGuard:
    def __init__(self, device, output, *, report="memory.json"):
        self.device = device
        self.report = output / report
        self.peak_mib = 0
        self.phase = "admission"
        self.phase_peaks = {}
        self.stop = Event()
        self.thread = Thread(target=self.monitor, daemon=True)
        self.uuid = str(torch.cuda.get_device_properties(device).uuid)
        if not self.uuid.startswith("GPU-"):
            self.uuid = f"GPU-{self.uuid}"

    def read(self):
        command = ["nvidia-smi", f"--id={self.uuid}", "--query-gpu=memory.used,memory.total",
                   "--format=csv,noheader,nounits"]
        result = subprocess.check_output(command, text=True, timeout=3)
        return tuple(map(int, next(csv.reader(result.splitlines()))))

    def record(self):
        used, _ = self.read()
        self.peak_mib = max(self.peak_mib, used)
        phase = self.phase
        self.phase_peaks[phase] = max(self.phase_peaks.get(phase, 0), used)
        if used > STOP_MIB:
            write_json(self.report, self.result("FAIL"))
            print(f"GPU guard stopped at {used} MiB with a {LIMIT_MIB} MiB ceiling", flush=True)
            os._exit(72)

    def monitor(self):
        try:
            while not self.stop.wait(.08):
                self.record()
        except (subprocess.SubprocessError, OSError, ValueError) as exc:
            print(f"GPU guard lost monitoring: {exc}", flush=True)
            os._exit(73)

    def result(self, status):
        return dict(status=status, gpu_uuid=self.uuid, limit_mib=LIMIT_MIB, early_stop_mib=STOP_MIB,
                    admission_max_mib=BACKGROUND_MAX_MIB, initial_mib=self.initial_mib,
                    torch_allocator_cap_mib=TORCH_CAP_MIB, device_peak_mib=self.peak_mib,
                    device_peak_by_phase_mib=self.phase_peaks)

    def __enter__(self):
        self.initial_mib, total = self.read()
        if self.initial_mib > BACKGROUND_MAX_MIB or total <= LIMIT_MIB:
            raise RuntimeError(f"The 26 GiB budget cannot be reserved from {self.initial_mib}/{total} MiB")
        # Original 2048-world run measured about 12 GiB process-wide.
        # Limit the Torch allocator separately and keep reserve for Warp,
        # the display, and other GPU allocations outside that allocator.
        torch.cuda.set_per_process_memory_fraction(TORCH_CAP_MIB*MIB /
                                                   torch.cuda.get_device_properties(self.device).total_memory,
                                                   self.device)
        self.record()
        self.thread.start()
        return self

    def __exit__(self, exc_type, *_):
        self.stop.set()
        self.thread.join()
        self.record()
        write_json(self.report, self.result("PASS" if exc_type is None else "FAIL"))
