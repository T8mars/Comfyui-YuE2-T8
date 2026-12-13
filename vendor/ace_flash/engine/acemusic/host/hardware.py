"""Best-effort host/GPU facts, without loading an inference framework or weights."""

import json
from pathlib import Path
import platform
import re
import subprocess

from ..process import NO_WINDOW


def output(command):
    """A missing or slow system utility must never prevent service startup."""
    try:
        return subprocess.check_output(
            command,
            text=True,
            encoding="utf-8",
            errors="replace",
            stderr=subprocess.DEVNULL,
            timeout=4,
            creationflags=NO_WINDOW,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def number(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def apple_available(text):
    """Estimate immediately reusable RAM from free, inactive and speculative pages.

    This is an OS memory snapshot, not a Metal allocation guarantee. Purgeable
    pages are not added: they can overlap the inactive page count.
    """
    page = re.search(r"page size of (\d+) bytes", text)
    counts = dict(re.findall(r"^(Pages (?:free|inactive|speculative)):\s+(\d+)\.", text, re.M))
    if page is None or len(counts) != 3:
        return None
    return int(page[1]) * sum(map(int, counts.values()))


def nvidia_gpus(text):
    result = []
    for row in text.splitlines():
        fields = [field.strip() for field in row.split(",")]
        if len(fields) != 4:
            continue
        index, name, total, available = fields
        result.append(
            dict(
                name=name,
                index=index,
                memory_kind="VRAM",
                total_bytes=number(total) * 2**20 if number(total) is not None else None,
                available_bytes=number(available) * 2**20 if number(available) is not None else None,
                available_estimate=False,
            )
        )
    return result


def detect():
    """Return OS-level inventory. Memory is sampled once during startup."""
    system = platform.system()
    result = dict(
        device=None,
        platform=f"{system} {platform.release()} · {platform.machine()}",
        gpus=[],
        memory_sample="startup",
    )
    if system == "Darwin":
        version = platform.mac_ver()[0]
        result["platform"] = f"macOS {version} · {platform.machine()}"
        result["device"] = output(["sysctl", "-n", "hw.model"]) or None
        chip = output(["sysctl", "-n", "machdep.cpu.brand_string"])
        # Select only public model fields; never publish the machine serial/UUID.
        try:
            info = json.loads(output(["system_profiler", "SPHardwareDataType", "-json"]))
            model = info.get("SPHardwareDataType", [{}])[0].get("machine_name")
            if model:
                result["device"] = f"{model} ({result['device']})" if result["device"] else model
        except (ValueError, TypeError, IndexError):
            pass
        total = number(output(["sysctl", "-n", "hw.memsize"]))
        if platform.machine() == "arm64":
            # Apple Silicon CPU/GPU share physical memory. Never label this as
            # dedicated VRAM, or subtract this process's usage to claim GPU free RAM.
            result["gpus"] = [
                dict(
                    name=chip or "Apple Silicon",
                    memory_kind="Unified memory",
                    total_bytes=total,
                    available_bytes=apple_available(output(["vm_stat"])),
                    available_estimate=True,
                )
            ]
        else:
            raw = output(["system_profiler", "SPDisplaysDataType", "-json"])
            try:
                result["gpus"] = [
                    dict(name=gpu.get("sppci_model"), memory_kind="VRAM")
                    for gpu in json.loads(raw).get("SPDisplaysDataType", [])
                ]
            except (ValueError, TypeError):
                pass
        return result

    if system == "Linux":
        try:
            result["device"] = Path("/sys/class/dmi/id/product_name").read_text().strip()
        except OSError:
            result["device"] = platform.machine()
    elif system == "Windows":
        result["device"] = (
            output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_ComputerSystem).Model",
                ]
            )
            or None
        )
    result["gpus"] = nvidia_gpus(
        output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ]
        )
    )
    if not result["gpus"] and system == "Linux":
        for device in sorted(Path("/sys/class/drm").glob("card[0-9]*/device")):
            try:
                if (device / "vendor").read_text().strip() != "0x1002":
                    continue
                total = number((device / "mem_info_vram_total").read_text())
                used = number((device / "mem_info_vram_used").read_text())
                name = (
                    (device / "product_name").read_text().strip() if (device / "product_name").exists() else "AMD GPU"
                )
                result["gpus"].append(
                    dict(
                        name=name,
                        memory_kind="VRAM",
                        total_bytes=total,
                        available_bytes=max(0, total - used) if total is not None and used is not None else None,
                        available_estimate=False,
                    )
                )
            except OSError:
                continue
    if not result["gpus"] and system == "Windows":
        name = output(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_VideoController).Name"])
        if name:
            result["gpus"] = [dict(name=name, memory_kind="VRAM")]
    return result
