"""Pinned, offline-first model discovery. Network access only on explicit download."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import urllib.request
from uuid import uuid4
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = Path(os.getenv("AMF_HOME", ROOT / ".runtime")).expanduser().resolve()
ENGINE = ROOT / "engine"
PYTHON = Path(
    os.getenv("AMF_PYTHON", RUNTIME / "engine" / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))
)
REV = "5d871e92f030e22ff9f2f8b1c61c78ffc7de6549"
CODE = "54cc0996633b726a1d01c7cec9e05816ef9b758e"
MANIFEST = json.loads(Path(__file__).with_name("manifest.json").read_text(encoding="utf-8"))
FOLDERS = {"bf16": "lm", **{x: f"lm-{x}" for x in ("int4", "int8", "fp8", "mxfp8")}}
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
MODEL_KEY = "ace_music_v1_flash"


def model_roots():
    roots = []
    if os.environ.get("AMF_MODELS"):
        roots.append(Path(os.environ["AMF_MODELS"]))
    try:
        import folder_paths

        roots.extend(map(Path, folder_paths.get_folder_paths(MODEL_KEY)))
    except (ImportError, KeyError):
        pass
    roots.append(RUNTIME / "models")
    paths = []
    for root in roots:
        root = root.expanduser().resolve()
        paths.append(root)
        if root.is_dir():
            paths.extend(p.resolve() for p in sorted(root.iterdir()) if p.is_dir() and (p / "dit").is_dir())
    return list(dict.fromkeys(paths))


def choose_root(name="auto"):
    # An explicit directory is authoritative even during the first download.
    if (not name or name == "auto") and os.environ.get("AMF_MODELS"):
        return Path(os.environ["AMF_MODELS"]).expanduser().resolve()
    roots = model_roots()
    if not name or name == "auto":
        return next((p for p in roots if (p / "config.json").is_file() and (p / "dit").is_dir()), roots[0])
    if Path(name) not in roots:
        raise ValueError("Unknown model root. Register it under ace_music_v1_flash or AMF_MODELS.")
    return Path(name)


def select_weights(name, precisions, drafter=False, *, prepared=False):
    """Prefer a complete local file set, respecting explicit model roots and precision."""
    primary = choose_root(name)
    roots = [primary] if (name and name != "auto") or os.environ.get("AMF_MODELS") else model_roots()
    fallback = complete = None
    for root in roots:
        for precision in precisions:
            if not (root / FOLDERS[precision]).is_dir():
                continue
            if fallback is None and root == primary:
                fallback = (root, precision)
            if not inspect_models(root, precision, drafter)["ready"]:
                continue
            if not prepared or not any(check_drafter_cache(root, precision)):
                return root, precision
            if complete is None:
                complete = (root, precision)
    return complete or fallback or (primary, precisions[0])


def files(precision, drafter=False):
    prefix = (FOLDERS[precision] + "/", "dit/", "decoder/") + (("drafter/",) if drafter else ())
    return [m for m in MANIFEST if "/" not in m["name"] or m["name"].startswith(prefix)]


def check_hash(path, m):
    sha = hashlib.sha256() if m["sha256"] else hashlib.sha1(f"blob {m['size']}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            sha.update(block)
    return sha.hexdigest() == (m["sha256"] or m["git"])


def check_metadata(path, name):
    """Read only small config files and weight headers during fast discovery."""
    if path.name == "config.json":
        config = json.loads(path.read_text("utf-8-sig"))
        if not isinstance(config, dict):
            raise ValueError("Expected a JSON object")
        if name == "config.json" and config.get("model") != "ace-music-v1-flash":
            raise ValueError("Unexpected model identifier")
    elif path.suffix == ".safetensors":
        with path.open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
            if not 1 < length < 100_000_000:
                raise ValueError("Invalid weight header length")
            header = json.loads(f.read(length))
        if not isinstance(header, dict) or not any(key != "__metadata__" for key in header):
            raise ValueError("Invalid weight header")
        if name == "dit/weights.safetensors":
            for layer in range(18, 24):
                for k in ("key", "value", "scale"):
                    field = f"model.transformer.layers.{layer}.refiner_{k}"
                    spec = header.get(field, {})
                    if (spec.get("dtype"), spec.get("shape")) != (
                        ("F32", []) if k == "scale" else ("BF16", [16, 2048])
                    ):
                        raise ValueError(f"Unexpected or missing tensor {field}")


def check_drafter_cache(root, precision, verify=False):
    """Check the artifacts published by lm_reduce_drafter.prepare without running the model."""
    folder = FOLDERS[precision]
    cache = root / folder / ".acemusic" / "drafter"
    marker = cache / "prepared-v1.json"
    config = cache / "config.json"
    weights = cache / "model.safetensors"
    missing = [p.relative_to(root).as_posix() for p in (marker, config, weights) if not p.is_file()]
    if missing:
        return missing, []
    path = marker
    try:
        record = json.loads(marker.read_text("utf-8"))
        inputs, outputs = record["inputs"], record["outputs"]
        # Large inputs already have SHA-256 digests in the pinned release manifest.
        # Full verification checks the corresponding files in inspect_models.
        expected = {m["name"]: m.get("sha256") for m in MANIFEST}
        for name in (
            "drafter/model.safetensors",
            "drafter/config.json",
            f"{folder}/model.safetensors",
            f"{folder}/config.json",
            f"{folder}/tokenizer.json",
            f"{folder}/tokenizer_config.json",
        ):
            digest = expected.get(name)
            if not digest and name.endswith("config.json"):
                digest = hashlib.sha256((root / name).read_bytes()).hexdigest()
            if not digest or inputs[name] != digest:
                raise ValueError(f"Wrong source: {name}")
        if not re.fullmatch("[0-9a-f]{64}", outputs[weights.name]):
            raise ValueError("Invalid weight digest")
        path = config
        raw = config.read_bytes()
        if hashlib.sha256(raw).hexdigest() != outputs[config.name]:
            raise ValueError("Drafter config digest mismatch")
        rows = json.loads(raw)["draft_vocab_size"]
        if type(rows) is not int or rows <= 0:
            raise ValueError("Invalid draft vocabulary size")
        path = weights
        with weights.open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
            if not 1 < length < 100_000_000:
                raise ValueError("Invalid weight header length")
            header = json.loads(f.read(length))
        for tensor in ("d2t", "lm_head.weight", "markov_head.markov_w2.weight"):
            if header[tensor]["shape"][0] != rows:
                raise ValueError(f"Wrong vocabulary in {tensor}")
        end = max(v["data_offsets"][1] for k, v in header.items() if k != "__metadata__")
        if end + 8 + length != weights.stat().st_size:
            raise ValueError("Drafter weight size mismatch")
        if verify and not check_hash(weights, {"sha256": outputs[weights.name]}):
            raise ValueError("Drafter weight digest mismatch")
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, RecursionError) as exc:
        return [], [f"{path.relative_to(root).as_posix()}: {exc}"]
    return [], []


def inspect_models(root, precision, drafter=False, verify=False, *, prepared=False):
    missing, bad, stat, total = [], [], [], 0
    for entry in files(precision, drafter):
        name = entry["name"]
        total += entry["size"]
        path = root / name
        try:
            if not path.is_file():
                if not (name.startswith("LICENSE") and not path.exists()):
                    missing.append(name)
                continue
            st = path.stat()
            stat.append((name, st.st_size, st.st_mtime_ns))
            if st.st_size != entry["size"] or (verify and not check_hash(path, entry)):
                bad.append(name)
                continue
            check_metadata(path, name)
        except (ValueError, OSError, TypeError, AttributeError, RecursionError) as exc:
            bad.append(f"{name}: {exc}")
    extra = {}
    if prepared:
        absent, invalid = check_drafter_cache(root, precision, verify)
        if absent or invalid:
            missing.extend(absent)
            bad.extend(invalid)
            extra["hint"] = "Run python setup.py --prepare-drafter --precision " + precision
    return dict(
        root=str(root),
        precision=precision,
        revision=REV,
        bytes=total,
        fingerprint=hashlib.sha256(json.dumps(stat).encode()).hexdigest(),
        missing=missing,
        invalid=bad,
        ready=not missing and not bad,
        hashed=verify,
        **extra,
    )


class Download:
    """One cancellable job, resumed with Range. Never publish a partial weight."""

    def __init__(self):
        self.state = dict(status="idle")
        self.lock = threading.Lock()
        self.cancel = threading.Event()

    def start(self, root, precision, drafter=False):
        with self.lock:
            if self.state["status"] == "running":
                raise ValueError("Download in progress")
            items = files(precision, drafter)
            self.cancel.clear()
            self.state = dict(status="running", done=0, total=sum(m["size"] for m in items), file="")
            threading.Thread(target=self.run, args=(root, items), daemon=True).start()
            return self.state.copy()

    def run(self, root, items):
        done = 0
        try:
            for m in items:
                if self.cancel.is_set():
                    break
                self.state.update(file=m["name"], done=done)
                path = root / m["name"]
                if not path.resolve().is_relative_to(root.resolve()):
                    raise ValueError("Download path escapes model folder")
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists():
                    if path.stat().st_size != m["size"] or not check_hash(path, m):
                        raise ValueError(
                            f"Existing file differs from revision {REV}: {path}. Choose a clean directory."
                        )
                else:
                    self.fetch(m, path, done)
                if self.cancel.is_set():
                    break
                done += m["size"]
                self.state.update(done=done)
            self.state.update(status="cancelled" if self.cancel.is_set() else "complete")
        except Exception as exc:
            self.state.update(status="cancelled" if self.cancel.is_set() else "failed", error=str(exc))

    def fetch(self, m, path, done):
        part = path.with_name(path.name + ".amf-part")
        if part.is_symlink():
            raise ValueError("Invalid partial download path")
        base = os.getenv("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
        url = f"{base}/ACE-Music/ACE-Music-V1-Flash/resolve/{REV}/{m['name']}"
        for attempt in range(6):
            if self.cancel.is_set():
                return
            offset = part.stat().st_size if part.is_file() else 0
            try:
                if offset > m["size"]:
                    part.replace(part.with_name(part.name + ".bad-" + uuid4().hex))
                    offset = 0
                if offset < m["size"]:
                    req = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
                    with urllib.request.urlopen(req, timeout=60) as r:
                        if r.status == 200:
                            offset = 0
                        elif r.status != 206 or not r.headers.get("Content-Range", "").startswith(
                            f"bytes {offset}-"
                        ):
                            raise OSError("Unexpected range response")
                        with part.open("ab" if offset else "wb") as f:
                            while not self.cancel.is_set():
                                block = r.read(1 << 20)
                                if not block:
                                    break
                                offset += len(block)
                                if offset > m["size"]:
                                    raise OSError("Incorrect file length")
                                f.write(block)
                                self.state.update(done=done + offset)
                if self.cancel.is_set():
                    return
                if offset != m["size"]:
                    raise OSError("Incomplete transfer")
                if not check_hash(part, m):
                    part.unlink()
                    raise OSError(f"Checksum mismatch for {m['name']}")
                part.replace(path)
                return
            except (OSError, EOFError):
                if attempt == 5:
                    raise
                self.cancel.wait(min(15, 2**attempt))


def hardware():
    result = dict(os=platform.system().lower(), arch=platform.machine(), gpus=[], unified_memory=False)
    try:
        import psutil

        result["ram_bytes"] = psutil.virtual_memory().total
    except ImportError:
        pass
    if sys.platform == "darwin" and platform.machine() == "arm64":
        result.update(
            unified_memory=True,
            gpus=[dict(index=0, vendor="apple", name="Apple silicon", total_bytes=result.get("ram_bytes", 0))],
        )
    if shutil.which("nvidia-smi"):
        try:
            rows = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader,nounits"],
                timeout=5,
                text=True,
                creationflags=NO_WINDOW,
            )
            for row in rows.splitlines():
                i, name, total, free = map(str.strip, row.split(","))
                result["gpus"].append(
                    dict(
                        index=int(i),
                        vendor="nvidia",
                        name=name,
                        total_bytes=int(total) << 20,
                        free_bytes=int(free) << 20,
                    )
                )
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    if not result["gpus"] and "torch" in sys.modules:
        torch = sys.modules["torch"]
        if getattr(torch.version, "hip", None) and torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                prop = torch.cuda.get_device_properties(i)
                result["gpus"].append(dict(index=i, vendor="amd", name=prop.name, total_bytes=prop.total_memory))
    return result


def recommend(device):
    size = device.get("total_bytes", 0) / 2**30
    vendor = device.get("vendor")
    launch = dict(low_vram=False, decoder_half=False, split_vocab=False, staged=False, loop_depth=2)
    if vendor == "apple":
        return dict(launch, runtime="mlx", precision="int4", staged=size < 32, tier="Apple silicon")
    if vendor == "amd":
        return dict(
            launch,
            runtime="nanovllm" if os.name == "nt" else "vllm",
            precision="bf16",
            staged=size < 6,
            low_vram=size < 10,
            tier="ROCm",
        )
    if vendor != "nvidia":
        return dict(launch, runtime="transformers", precision="bf16", staged=True, tier="CPU")
    # A shared ComfyUI machine may have other resident models. Size initial
    # placement using the available budget and keep that choice until release.
    physical = size
    free = device.get("free_bytes", device["total_bytes"]) / 2**30
    shared = physical - free > 2.0
    if shared:
        size = max(0.0, min(physical, free - 1))
    p = "bf16" if size > 22 else "int8" if size > 8.5 else "int4"
    if 6.5 < size <= 8.5:
        if re.search(r"RTX\s*50", device["name"]):
            p = "mxfp8"
        elif re.search(r"RTX\s*40", device["name"]):
            p = "fp8"
    kv, share = (
        (4096, 0.6)
        if size > 22
        else (2048, 0.5)
        if size > 12.5
        else (1024, 0.4)
        if size > 10.5
        else (512, 0.3 if size > 6.5 else 0.5)
    )
    if shared:
        share = round(min(share, max(0.1, 0.5 * size / max(physical, 1))), 3)
    return dict(
        runtime="vllm",
        precision=p,
        staged=size <= 6.5,
        low_vram=size <= 12.5 or shared,
        split_vocab=size <= 10.5,
        decoder_half=size <= 12.5 or shared,
        loop_depth=2,
        kv_mib=min(1024, kv) if shared else kv,
        gpu_share=share,
        tier=f"{round(size)} GB" + (" available" if shared else ""),
    )
