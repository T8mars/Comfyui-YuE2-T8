"""Local executor transport and deployment choices. No HTTP daemon, no global Python imports."""

from __future__ import annotations

import errno
import json
import math
import os
import queue
import signal
import subprocess
import threading
from concurrent.futures import Future
from pathlib import Path
from uuid import uuid4

from .assets import (
    CODE,
    ENGINE,
    FOLDERS,
    NO_WINDOW,
    PYTHON,
    select_weights,
    hardware,
    inspect_models,
    recommend,
)

LIMIT = 4 * 1024 * 1024


def _numeric(name, value, minimum, maximum, *, integer=False):
    if type(value) not in (int, float, str):
        raise ValueError(f"Invalid {name}")
    try:
        number = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid {name}") from exc
    if not math.isfinite(number) or not minimum <= number <= maximum or integer and not number.is_integer():
        raise ValueError(f"Invalid {name}")
    return int(number) if integer else number


def resolve(config, hw=None):
    if hw is None:
        hw = {"gpus": []} if config.get("device") == "cpu" else hardware()
    gpu = _numeric("gpu", config.get("gpu", 0), 0, 63, integer=True)
    device = next((d for d in hw["gpus"] if d["index"] == gpu), {})
    if config.get("device") == "cpu":
        device = {}
    elif not device and hw["gpus"] and config.get("device", "auto") in ("auto", "cuda"):
        available = ", ".join(str(d["index"]) for d in hw["gpus"])
        raise ValueError(f"找不到 GPU {gpu}，检测到的设备编号为 {available}。")
    auto = recommend(device)
    choice = {**auto, **{k: v for k, v in config.items() if v is not None and v != "auto"}}
    if choice.get("device") == "cpu" and config.get("runtime", "auto") == "auto":
        choice.update(runtime="transformers", precision="bf16")
    lm = choice["runtime"]
    audio = choice.get("audio_backend", "mlx" if lm == "mlx" else "cpp" if lm == "cpp" else "pytorch")
    precision = choice["precision"]
    if choice.get("device", "auto") not in ("auto", "cpu", "mps", "cuda", "musa"):
        raise ValueError("Unknown device")
    if choice.get("device") == "cpu" and lm == "vllm":
        raise ValueError("Use transformers for CPU inference")
    for name in ("low_vram", "staged", "decoder_half", "split_vocab", "drafter", "full_warmup"):
        if name in choice and type(choice[name]) is not bool:
            raise ValueError(f"{name} must be a boolean")
    for name, minimal, maximum in (("kv_mib", 0, 131072), ("draft_text", -1, 64), ("draft_music", -1, 64)):
        if name in choice:
            choice[name] = _numeric(name, choice[name], minimal, maximum, integer=True)
    for name, maximum in (("gpu_share", 1), ("audio_gib", 128)):
        if name in choice:
            choice[name] = _numeric(name, choice[name], 0, maximum)
    for name in ("kv_mib", "gpu_share", "audio_gib"):
        if choice.get(name) == 0:
            if name in auto:
                choice[name] = auto[name]
            else:
                choice.pop(name)
    if choice.get("compile_audio", "auto") not in ("auto", "on", "off"):
        raise ValueError("Invalid compilation mode")
    if lm not in ("mlx", "vllm", "transformers", "nanovllm", "cpp") or audio not in ("mlx", "pytorch", "cpp"):
        raise ValueError("Unknown inference backend")
    if (
        not isinstance(precision, str)
        or precision not in FOLDERS
        or type(choice["loop_depth"]) is not int
        or choice["loop_depth"] not in (1, 2, 3)
    ):
        raise ValueError("Invalid precision, GPU or loop depth")
    if lm == "transformers":
        if config.get("precision", "auto") not in ("auto", "bf16"):
            raise ValueError("Transformers requires BF16")
        precision = "bf16"
    if lm in ("mlx", "cpp") and precision not in ("bf16", "int4", "int8"):
        raise ValueError("This backend supports 4, 8 or 16 bits only")
    disk = "bf16" if lm in ("cpp", "mlx") else precision
    candidates = [disk]
    if config.get("precision", "auto") == "auto" and lm in ("vllm", "nanovllm"):
        candidates.extend(p for p in ("int8", "int4", "bf16") if p != disk)
    draft = bool(choice.get("drafter", False))
    folder, disk = select_weights(config.get("models"), candidates, draft, prepared=draft and lm == "vllm")
    if lm not in ("cpp", "mlx"):
        precision = disk
    if (
        device.get("vendor") == "nvidia"
        and disk == "bf16"
        and lm in ("vllm", "nanovllm", "transformers")
        and config.get("staged", "auto") == "auto"
        and device.get("free_bytes", 2**60) < 12 * 2**30
    ):
        choice["staged"] = True
    if draft and lm not in ("vllm", "mlx", "cpp"):
        raise ValueError(f"{lm} does not accept an external drafter")
    choice.update(
        precision=precision,
        audio_backend=audio,
        gpu=gpu,
        models=str(folder),
        drafter=draft,
        disk_precision=disk,
        code_revision=CODE,
    )
    return choice


def inactive_options(cfg):
    """Inputs that do not change this backend's arguments or environment."""
    ignored = {"fingerprint", "mode", "tier"}
    if cfg.get("runtime") != "vllm":
        ignored.update(("kv_mib", "gpu_share"))
    if cfg.get("runtime") not in ("mlx", "cpp") or not cfg.get("drafter"):
        ignored.update(("draft_text", "draft_music"))
    if cfg.get("device") == "cpu":
        ignored.add("gpu")
    return ignored


def command(cfg):
    root = Path(cfg["models"])
    lm = cfg["runtime"]
    audio = cfg["audio_backend"]
    args = ["--models", str(root), "--fixed-window", "--backend", audio, "--lm-backend", lm]
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "ACEMUSIC_SUPERVISOR_PID")
    }
    env.update(
        PYTHONUTF8="1",
        PYTHONIOENCODING="utf-8",
        PYTHONNOUSERSITE="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        ACEMUSIC_DEFER_MODELS="1",
        ACEMUSIC_LOOP_DEPTH=str(cfg["loop_depth"]),
        TOKENIZERS_PARALLELISM="false",
    )
    env["PATH"] = str(PYTHON.parent) + os.pathsep + env.get("PATH", "")
    env["AMF_LOAD_ONLY"] = "0" if cfg.get("full_warmup", False) else "1"
    if cfg.get("compile_audio", "auto") in ("off", "on"):
        env["ACEMUSIC_COMPILE"] = "0" if cfg["compile_audio"] == "off" else "1"
    if cfg["staged"]:
        args += ["--staged"]
    if cfg.get("device", "auto") != "auto":
        if cfg["device"] not in ("cpu", "cuda", "mps", "musa"):
            raise ValueError("Unknown compute device")
        if audio == "pytorch":
            args.extend(["--audio-device", cfg["device"]])
        if lm in ("transformers", "nanovllm"):
            args.extend(["--lm-device", cfg["device"]])
    if cfg.get("device") == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    elif cfg.get("gpu", 0) or "CUDA_VISIBLE_DEVICES" not in env:
        env["CUDA_VISIBLE_DEVICES"] = str(int(cfg.get("gpu", 0)))
    for key in ("low_vram", "split_vocab", "decoder_half"):
        env["ACEMUSIC_" + key.upper()] = "1" if cfg[key] else "0"
    if cfg.get("audio_gib"):
        env["ACEMUSIC_AUDIO_VRAM_GIB"] = str(float(cfg["audio_gib"]))
    target = root / FOLDERS[cfg["disk_precision"]]
    args.extend(["--target", str(target)])
    if lm in ("mlx", "cpp"):
        args.extend(["--bits", str({"int4": 4, "int8": 8, "bf16": 16}[cfg["precision"]])])
        for stage in ("draft_text", "draft_music"):
            n = int(cfg.get(stage, -1)) if cfg["drafter"] else 0
            if n >= 0:
                args.extend(["--" + stage.replace("_", "-"), str(n)])
    if lm == "vllm":
        if cfg.get("kv_mib"):
            args.extend(["--kv-cache-memory-bytes", str(int(cfg["kv_mib"]) << 20)])
        if cfg.get("gpu_share"):
            args.extend(["--gpu-memory-utilization", str(float(cfg["gpu_share"]))])
        if cfg["drafter"]:
            # A cold media executor does not load the models. Check the cache before wake.
            args.extend(["--drafter", str(target / ".acemusic" / "drafter")])
    if lm == "mlx" and cfg["drafter"]:
        args.extend(["--drafter", str(root / "drafter")])
    return args, env


def model_status(cfg, verify=False):
    return inspect_models(
        Path(cfg["models"]),
        cfg["disk_precision"],
        cfg["drafter"],
        verify,
        prepared=cfg["runtime"] == "vllm" and cfg["drafter"],
    )


def preflight(cfg, verify=False):
    if not PYTHON.is_file():
        raise RuntimeError(f"ACE runtime missing: {PYTHON}. Run python setup.py --install")
    check = model_status(cfg, verify)
    if not check["ready"]:
        raise FileNotFoundError(
            f"Check {check['root']} (missing or invalid): "
            + ", ".join(check["missing"] + check["invalid"])
            + (". " + check["hint"] if check.get("hint") else "")
        )
    return check["fingerprint"]


class WindowsJob:
    """Keep the whole executor tree in a private, kill-on-close Job Object."""

    def __init__(self, proc):
        import ctypes as c
        from ctypes import wintypes as w

        class Basic(c.Structure):
            _fields_ = [
                ("per_proc", c.c_int64),
                ("per_job", c.c_int64),
                ("flags", w.DWORD),
                ("min", c.c_size_t),
                ("max", c.c_size_t),
                ("active", w.DWORD),
                ("affinity", c.c_size_t),
                ("priority", w.DWORD),
                ("scheduling", w.DWORD),
            ]

        class Extended(c.Structure):
            _fields_ = [("basic", Basic), ("io", c.c_uint64 * 6), ("memory", c.c_size_t * 4)]

        kernel = c.WinDLL("kernel32", use_last_error=True)
        kernel.CreateJobObjectW.restype = w.HANDLE
        kernel.SetInformationJobObject.argtypes = [w.HANDLE, c.c_int, c.c_void_p, w.DWORD]
        kernel.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
        kernel.CloseHandle.argtypes = [w.HANDLE]
        self.kernel = kernel
        self.handle = kernel.CreateJobObjectW(None, None)
        limits = Extended()
        limits.basic.flags = 0x2000
        if (
            not self.handle
            or not kernel.SetInformationJobObject(self.handle, 9, c.byref(limits), c.sizeof(limits))
            or not kernel.AssignProcessToJobObject(self.handle, int(proc._handle))
        ):
            error = c.WinError(c.get_last_error())
            self.close()
            raise error

    def close(self):
        if self.handle:
            self.kernel.CloseHandle(self.handle)
            self.handle = None


def capabilities(info):
    if not isinstance(info, dict) or info.get("readiness") not in ("cold", "warming", "ready", "failed"):
        raise RuntimeError("Invalid ACE executor readiness")
    return info


class Executor:
    """Correlate replies without blocking the stream of status and audio reports."""

    def __init__(self, out, cfg, *, python=PYTHON, prefix=()):
        args, env = command(cfg)
        env.pop("T8_ACE_ADAPTER", None)
        if cfg.get("lora"):
            if cfg["runtime"] != "transformers" or cfg["precision"] != "bf16":
                raise ValueError("ACE LoRA 需要 Transformers BF16")
            env["T8_ACE_ADAPTER"] = json.dumps(dict(out=str(out), models=cfg["models"],
                config=dict(loop_depth=cfg["loop_depth"], lora=cfg["lora"], lora_aux=cfg.get("lora_aux"))))
        self.out = out
        self.log = out / "engine.log"
        self.lock = threading.Lock()
        self.replies = {}
        self.events = queue.Queue()
        self.closed = False
        self.job = None
        with self.log.open("ab") as log:
            self.proc = subprocess.Popen(
                [str(python), *prefix, "-m", "acemusic.engine", "--out", str(out), *args],
                cwd=ENGINE,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                creationflags=NO_WINDOW,
                start_new_session=os.name != "nt",
            )
        try:
            if os.name == "nt":
                self.job = WindowsJob(self.proc)
                self._write({"version": 1, "op": "supervised"})
            self.reader = threading.Thread(target=self._read, daemon=True, name="AMF-executor")
            self.reader.start()
            hello = self.call("hello", timeout=60)
            if not isinstance(hello, dict) or hello.get("protocol") != 1:
                raise RuntimeError("Unsupported ACE executor protocol")
            self.info = capabilities(hello.get("info"))
        except BaseException:
            self.close()
            raise

    def _write(self, packet):
        line = json.dumps(packet, ensure_ascii=False, allow_nan=False).encode() + b"\n"
        if len(line) > LIMIT:
            raise ValueError("Executor message exceeds 4 MiB")
        self.proc.stdin.write(line)
        self.proc.stdin.flush()

    def _read(self):
        reason = "ACE executor exited. See " + str(self.log)
        try:
            while line := self.proc.stdout.readline(LIMIT + 1):
                if len(line) > LIMIT:
                    raise RuntimeError("Oversized executor message")
                reply = json.loads(line)
                if reply.get("version") != 1:
                    raise RuntimeError("Invalid protocol version")
                if "request" not in reply:
                    if not isinstance(reply.get("kind"), str):
                        raise RuntimeError("Missing ACE executor event type or request ID")
                    self.events.put(reply)
                    continue
                # A malformed reply must still have a pending caller when the reader fails.
                if (
                    not isinstance(reply["request"], str)
                    or not reply["request"]
                    or ("error" in reply) == ("result" in reply)
                ):
                    raise RuntimeError("Invalid ACE executor reply")
                with self.lock:
                    future = self.replies.pop(reply["request"], None)
                if future is not None:
                    if "error" in reply:
                        future.set_exception(
                            (ValueError if reply.get("error_type") == "invalid" else RuntimeError)(reply["error"])
                        )
                    else:
                        future.set_result(reply["result"])
        except Exception as exc:
            reason += " " + str(exc)
        finally:
            with self.lock:
                self.closed = True
                for future in self.replies.values():
                    future.set_exception(RuntimeError(reason))
                self.replies.clear()
            self.events.put(dict(kind="exit", message=reason))

    def call(self, op, data=None, timeout=None):
        key = uuid4().hex
        future = Future()
        with self.lock:
            if self.closed:
                raise RuntimeError("Executor is closed")
            self.replies[key] = future
            try:
                self._write(dict(version=1, request=key, op=op, data=data or {}))
            except BaseException:
                self.replies.pop(key, None)
                raise
        try:
            return future.result(timeout)
        finally:
            with self.lock:
                self.replies.pop(key, None)

    def close(self):
        with self.lock:
            if not self.closed or self.proc.poll() is None:
                self.closed = True
                try:
                    self._write(dict(version=1, op="shutdown"))
                except OSError:
                    pass
        try:
            reading = getattr(self, "reader", None) is not None and self.reader.ident is not None
            self.proc.wait(timeout=30 if reading else 1)
        except subprocess.TimeoutExpired:
            if os.name != "nt":
                os.killpg(self.proc.pid, signal.SIGKILL)
            else:
                self.proc.kill()
            self.proc.wait(timeout=10)
        finally:
            if self.job:
                self.job.close()
            if reading:
                self.reader.join(timeout=3)
            try:
                self.proc.stdin.close()
            except BrokenPipeError:
                pass
            except OSError as exc:
                # Windows reports EINVAL while flushing a pipe after a child exits.
                # Preserve the actual startup failure and the engine.log location.
                if os.name != "nt" or exc.errno != errno.EINVAL or self.proc.poll() is None:
                    raise
            finally:
                self.proc.stdout.close()
