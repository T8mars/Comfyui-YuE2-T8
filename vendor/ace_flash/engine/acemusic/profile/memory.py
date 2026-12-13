"""Low-frequency, out-of-process memory sampling. Device totals include other applications."""

import json
import os
import re
import sys
import ctypes
from threading import Event, Thread
from time import perf_counter

from .device import amd_cards, output


def resident_bytes(pids):
    """Return one RSS per live model process, including children and deduplicating shared workers."""
    if not pids:
        return {}
    try:
        import psutil
    except ImportError:
        psutil = None
    if psutil is not None:
        workers = {}
        try:
            for pid in pids:
                process = psutil.Process(pid)
                workers.update((p.pid, p) for p in [process, *process.children(recursive=True)])
            return {p.pid: p.memory_info().rss for p in workers.values()}
        except (psutil.Error, OSError):
            return {}
    if sys.platform == "win32":
        command = [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_Process | ForEach-Object { "
            "'{0} {1} {2}' -f $_.ProcessId,$_.ParentProcessId,($_.WorkingSetSize / 1KB -as [long]) }",
        ]
    else:
        command = ["ps", "-axo", "pid=,ppid=,rss="]
    processes = [
        tuple(map(int, line.split()))
        for line in output(command).splitlines()
        if re.fullmatch(r"\s*\d+\s+\d+\s+\d+\s*", line)
    ]
    owned = set(pids)
    while children := {pid for pid, parent, _ in processes if parent in owned} - owned:
        owned.update(children)
    return {pid: rss * 1024 for pid, _, rss in processes if pid in owned}


class MacUsage(ctypes.Structure):
    # Darwin sys/resource.h, rusage_info_v4. Keep the full struct for the kernel write.
    _fields_ = [
        ("uuid", ctypes.c_uint8 * 16),
        ("prior_to_footprint", ctypes.c_uint64 * 7),
        ("footprint", ctypes.c_uint64),
        ("prior_to_peak", ctypes.c_uint64 * 20),
        ("lifetime_peak", ctypes.c_uint64),
        ("remaining", ctypes.c_uint64 * 6),
    ]


def footprint_reader():
    if sys.platform != "darwin":
        return None
    try:
        read = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage
        read.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.POINTER(MacUsage))
        read.restype = ctypes.c_int
        return read
    except (AttributeError, OSError):
        return None


class MemoryProbe:
    def __init__(self, device):
        self.runtime = device["gpu"].get("runtime")
        self.read_footprint = footprint_reader()
        self.card = None
        visible = {
            "musa": "MUSA_VISIBLE_DEVICES",
            "rocm": "HIP_VISIBLE_DEVICES",
        }.get(self.runtime, "CUDA_VISIBLE_DEVICES")
        self.gpu_id = device["gpu"].get("uuid") or os.environ.get(visible, "0").split(",")[0]
        if self.runtime == "metal":
            self.source = "IORegistry AGX In use system memory (device-wide unified memory)"
        elif self.runtime == "cuda":
            self.source = f"nvidia-smi memory.used (whole device {self.gpu_id})"
        elif self.runtime == "musa":
            self.source = f"mthreads-gmi FB Memory Usage.Used (whole device {self.gpu_id})"
        elif self.runtime == "rocm" and len(cards := amd_cards()) == 1:
            self.card = cards[0] / "mem_info_vram_used"
            self.source = f"amdgpu device VRAM ({self.card.parent.parent.name})"
        else:
            self.source = None

    def gpu_mib(self):
        if self.runtime == "metal":
            stats = output(["ioreg", "-r", "-d", "1", "-c", "AGXAccelerator", "-l"])
            match = re.search(r'"In use system memory"\s*=\s*(\d+)', stats)
            return round(int(match[1]) / 2**20, 1) if match else None
        if self.runtime == "cuda":
            used = output(
                [
                    "nvidia-smi",
                    "--id",
                    self.gpu_id,
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ]
            )
            return int(used) if used.isdigit() else None
        if self.runtime == "musa":
            # The JSON report follows the tool's banner; parse from the first brace.
            report = output(["mthreads-gmi", "-q", "-i", self.gpu_id, "--json"])
            try:
                usage = json.loads(report[report.index("{") :])["GPU"][0]["FB Memory Usage"]
                return round(int(str(usage["Used"]).removesuffix("MiB")), 1)
            except (ValueError, KeyError, IndexError):
                return None
        if self.card:
            try:
                return round(int(self.card.read_text()) / 2**20, 1)
            except (ValueError, OSError):
                pass
        return None


class Sampler:
    def __init__(self, probe, pipeline, baseline=None, startup_peak=None):
        self.baseline = baseline
        self.startup_peak = startup_peak
        self.probe = probe
        self.pipeline = pipeline
        self.started = perf_counter()
        self.stop = Event()
        self.series = []
        self.latest = None
        self.peaks = {"worker_rss_mib": None, "device_used_mib": None, "worker_footprint_mib": None}
        self.process_peaks = {}
        self.thread = Thread(target=self.collect, daemon=True)

    def collect(self):
        # Keep the full peaks even when the time series is thinned for long CPU runs.
        interval = 1
        tick = 0
        while not self.stop.is_set() or not self.series:
            workers = list(self.pipeline.workers.copy().values())
            pids = {w.process.pid for w in workers if hasattr(w, "process")}
            residents = resident_bytes(pids)
            footprints = []
            if self.probe.read_footprint:
                for pid in residents:
                    usage = MacUsage()
                    if self.probe.read_footprint(pid, 4, ctypes.byref(usage)) == 0:
                        footprints.append(usage.footprint)
                        self.process_peaks[pid] = max(self.process_peaks.get(pid, 0), usage.lifetime_peak)
            point = {
                "seconds": round(perf_counter() - self.started, 2),
                "worker_rss_mib": round(sum(residents.values()) / 2**20, 1) if residents else None,
                "worker_footprint_mib": (
                    round(sum(footprints) / 2**20, 1) if footprints and len(footprints) == len(residents) else None
                ),
                "device_used_mib": self.probe.gpu_mib(),
            }
            for name, value in self.peaks.items():
                measured = point[name]
                if measured is not None and (value is None or measured > value):
                    self.peaks[name] = measured
            self.latest = point
            if tick % interval == 0:
                self.series.append(point)
                if len(self.series) >= 240:
                    self.series = self.series[::2]
                    interval *= 2
            tick += 1
            self.stop.wait(1)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()

    def readings(self):
        # Each row includes the cost of loading and warming its shared recipe.
        peaks = self.peaks.copy()
        measured = [v for v in (self.startup_peak, peaks["device_used_mib"]) if v is not None]
        peak = max(measured) if measured else None
        increase = None
        if self.baseline is not None and peak is not None:
            peak = max(self.baseline, peak)
            increase = round(peak - self.baseline, 1)
        return dict(
            peaks, baseline_device_used_mib=self.baseline, peak_device_used_mib=peak, device_peak_increase_mib=increase
        )

    def report(self):
        return {
            **self.readings(),
            "gpu_source": self.probe.source,
            "series": self.series,
            "process_lifetime_peak_sum_mib": (
                round(sum(self.process_peaks.values()) / 2**20, 1) if self.process_peaks else None
            ),
        }

    def phase_peaks(self, samples, origin):
        """Tag retained readings that fell inside a stage. A shared device can serve overlapping stages."""
        spans = {}
        for sample in samples:
            for name, stage in sample["stages"].items():
                spans.setdefault(name, []).extend((s["start"], s["end"]) for s in stage["spans"])
            for window in sample["windows"]:
                end = sample["queue_seconds"] + window["elapsed"]
                spans.setdefault(window["event"], []).append((end - window.get("seconds", 0), end))
        by_stage = {}
        for name, intervals in spans.items():
            points = [
                p for p in self.series if any(a <= p["seconds"] + self.started - origin <= b for a, b in intervals)
            ]
            by_stage[name] = {
                key: max((p[key] for p in points if p[key] is not None), default=None) for key in self.peaks
            }
        return by_stage
