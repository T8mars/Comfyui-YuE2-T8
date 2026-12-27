"""Optional YuE2-VAE-RS audio decoders: x3 v1 and v2, and the 256 chain.

The decoders read the same YuE2 latents as the pinned YuE2-Vae; only the latent-to-audio step changes. YuE2-Vae stays the
pinned bundle model for everything else. Weights: CC BY-NC 4.0, by Ruach Studio and Viktor Zhuromskyy, from m-a-p's
YuE2-Vae (https://huggingface.co/goldhub/YuE2-RS-Finetunes/tree/main/VAE-RS, DOI 10.5281/zenodo.24167962).
The 256 chain is two files in a folder of its own: U1 lifts the latents to a wider one, D256 decodes that
(https://huggingface.co/goldhub/YuE2-VAE-RS-x3). It is ready only when both are whole.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

from .model_verify import sha256
from .settings import model_directory

STANDARD = "standard"
DIRECTORY = "YuE2-VAE-RS"
SOURCE = "goldhub/YuE2-RS-Finetunes"
REVISION = "b371be93fe7320c7084813b4f5967a6820756a06"
# x3 needs 60 latent frames of context on each side of a tile; the loader refuses a shorter halo.
HALO_FRAMES = 60
DECODER_TENSORS = 427
DECODERS = {
    "rs_x3_v1": {"step": "161953", "files": {
        "YuE2-VAE-RS-x3_v1.safetensors": {
            "size": 803071224, "sha256": "a88c8da0d0913115953196b01aaf770ea128ab224bde090a8f34ee46db3bb039"},
        "YuE2-VAE-RS-x3_v1-full.safetensors": {
            "size": 1068062656, "sha256": "6a946cc308dc580220d77420408cdd8c4854bbb12e5705c4c83f5c829fa1b5ba"},
    }},
    "rs_x3_v2": {"step": "155030", "files": {
        "YuE2-VAE-RS-x3_v2.safetensors": {
            "size": 803071224, "sha256": "114da484c564a265a694f019d0715cde2f87da88815a054f72ce77c5250f1a0c"},
        "YuE2-VAE-RS-x3_v2-full.safetensors": {
            "size": 1068062656, "sha256": "230052bb633cbc98f5d80565b62ea2a8f95a6856c749c16aa4c9050df5fbef2e"},
    }},
}
_DECODER_PARTS = {"conv1", "pre", "blocks", "snake1", "conv2"}
CHAIN = "rs_256_v1"
CHAIN_DIRECTORY = "YuE2-VAE-RS-256"
CHAIN_SOURCE = "goldhub/YuE2-VAE-RS-x3"
CHAIN_REVISION = "4078932ea3ac00bebd8b70121b067462a397cb6d"
# D256 needs 64 latent frames of context on each side of a tile; U1 always reads the whole song.
CHAIN_HALO_FRAMES = 64
CHAIN_FILES = {
    "upscaler": {"file": "YuE2-VAE-RS-U1_v1_165K.safetensors", "size": 39327328,
                 "sha256": "fd84d3124839382df02ff4c6c84624b9db35e1e52a5c6e95ebe3166ffdfce841",
                 "tensors": 68, "input": ("inp.weight", [384, 64, 3])},
    "decoder": {"file": "YuE2-VAE-RS-D256_v1_60K.safetensors", "size": 813032752,
                "sha256": "34ce31a4873d67a11454f9cb6e2f383572c6087a90d1aa81b2db3877544b1420",
                "tensors": 427, "input": ("conv1.parametrizations.weight.original1", [2048, 128, 13])},
}
CHOICES = (STANDARD, *DECODERS, CHAIN)


def normalize(value) -> str:
    name = STANDARD if value is None else value
    if not isinstance(name, str) or name not in CHOICES:
        raise ValueError("音频解码器必须是以下之一：" + "、".join(CHOICES))
    return name


def download_url(filename: str) -> str:
    source, revision = SOURCE, REVISION
    if any(entry["file"] == filename for entry in CHAIN_FILES.values()):
        source, revision = CHAIN_SOURCE, CHAIN_REVISION
    return f"https://huggingface.co/{source}/resolve/{revision}/VAE-RS/{filename}"


def directory(root: Path, name: str = DIRECTORY) -> Path:
    return model_directory(root.resolve(), strict=True) / name


def readiness(root: Path) -> dict[str, bool]:
    """What a request would be told, for the UI: the same file choice and size check as resolve(verify=False)."""
    ready = {}
    for name in CHOICES[1:]:
        try:
            ready[name] = resolve(root, name, verify=False, diagnose=False) is not None
        except (OSError, ValueError):
            ready[name] = False
    return ready


def _header(path: Path) -> tuple[dict, dict] | str:
    """The metadata and tensor entries of a safetensors file, or why they cannot be read."""
    try:
        with path.open("rb") as stream:
            length = struct.unpack("<Q", stream.read(8))[0]
            if not 0 < length <= 64 * 2**20:
                raise ValueError
            header = json.loads(stream.read(length))
        if not isinstance(header, dict):
            raise ValueError
    except (OSError, ValueError, struct.error, RecursionError):
        return "不是可读取的 safetensors 文件（下载不完整或已损坏）"
    metadata = header.pop("__metadata__", None)
    metadata = {} if metadata is None else metadata
    if not isinstance(metadata, dict):
        return "safetensors 文件头无效：__metadata__ 不是对象（文件已损坏或被改写）"
    broken = next((key for key, value in header.items() if not isinstance(value, dict)), None)
    if broken is not None:
        return f"safetensors 文件头无效：张量 {broken[:80]} 的条目不是对象（文件已损坏或被改写）"
    return metadata, header


def _diagnose(path: Path, name: str) -> str:
    """Why a file under a release name is not that release, from its safetensors header only."""
    found = _header(path)
    if isinstance(found, str):
        return found
    metadata, header = found
    tensors = {key: value for key, value in header.items() if key.split(".")[0] in _DECODER_PARTS}
    if not tensors:
        return "文件中没有 YuE2-VAE-RS 解码器张量；原版 YuE2-Vae 请放在 YuE2-Vae 目录"
    dtypes = sorted({str(value.get("dtype")) for value in tensors.values()})
    if dtypes != ["F32"]:
        return (f"解码器张量精度为 {'、'.join(dtypes)}；VAE-RS 只以 float32 发布和验证，"
                "半精度或量化副本不能按发布效果解码")
    if len(tensors) != DECODER_TENSORS:
        return f"解码器张量为 {len(tensors)} 个，发布版为 {DECODER_TENSORS} 个；文件不完整或被裁剪"
    step = str(metadata.get("step", ""))
    for other, spec in DECODERS.items():
        if other != name and step == spec["step"]:
            return f"这是 {other} 的文件，不是 {name}"
    if step != DECODERS[name]["step"]:
        return f"训练步数 {step or '未知'} 与 {name} 发布版 {DECODERS[name]['step']} 不符"
    return "内容与发布版不一致（下载不完整或已损坏）"


def _diagnose_chain(path: Path, role: str) -> str:
    """Why a file of the 256 chain is not the released one, from its safetensors header only."""
    found = _header(path)
    if isinstance(found, str):
        return found
    _, tensors = found
    fits = {key for key, entry in CHAIN_FILES.items() if tensors.get(entry["input"][0], {}).get("shape") == entry["input"][1]}
    entry = CHAIN_FILES[role]
    if role not in fits and fits:
        return f"这是 {CHAIN_FILES[fits.pop()]['file']} 的内容，两个文件放反了"
    if role not in fits:
        return "不是 256 解码链的张量；x3 解码器请放在 YuE2-VAE-RS 目录，原版 YuE2-Vae 请放在 YuE2-Vae 目录"
    dtypes = sorted({str(value.get("dtype")) for value in tensors.values()})
    if dtypes != ["F32"]:
        return f"张量精度为 {'、'.join(dtypes)}；256 解码链只以 float32 发布和验证"
    if len(tensors) != entry["tensors"]:
        return f"张量为 {len(tensors)} 个，发布版为 {entry['tensors']} 个；文件不完整或被裁剪"
    return "内容与发布版不一致（下载不完整或已损坏）"


def _resolve_chain(root: Path, *, verify: bool, diagnose: bool) -> dict:
    """Both files of the 256 chain as verified identities. Either one missing or wrong refuses the chain."""
    base = directory(root, CHAIN_DIRECTORY)
    paths = {role: base / entry["file"] for role, entry in CHAIN_FILES.items()}
    missing = [CHAIN_FILES[role] for role, path in paths.items() if not (path.exists() or path.is_symlink())]
    if missing:
        raise FileNotFoundError(f"未找到音频解码器 {CHAIN}：两个文件都需要放到 {base}，缺少 " + "；".join(
            f"{entry['file']}，下载地址：{download_url(entry['file'])}，SHA-256：{entry['sha256']}" for entry in missing))
    # Every size first: a truncated file is refused before the other one is hashed.
    for check_hash in ((False, True) if verify else (False,)):
        for role, path in paths.items():
            entry = CHAIN_FILES[role]
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"音频解码器 {CHAIN} 必须是普通文件，不接受符号链接或文件夹：{path}")
            if sha256(path) == entry["sha256"] if check_hash else path.stat().st_size == entry["size"]:
                continue
            if not diagnose:
                raise ValueError(f"音频解码器 {CHAIN} 文件大小或哈希不符")
            raise ValueError(f"音频解码器 {CHAIN} 不是发布版文件：{path}；{_diagnose_chain(path, role)}；"
                             f"期望 SHA-256：{entry['sha256']}；重新下载：{download_url(path.name)}")
    files = {role: {"file": f"{CHAIN_DIRECTORY}/{path.name}", "path": str(path), "bytes": CHAIN_FILES[role]["size"],
                    "sha256": CHAIN_FILES[role]["sha256"]} for role, path in paths.items()}
    return {"release": CHAIN, **files["decoder"], "upscaler": files["upscaler"], "source": CHAIN_SOURCE,
            "revision": CHAIN_REVISION, "halo_frames": CHAIN_HALO_FRAMES}


def record(decoder: dict) -> dict:
    """What manifests keep of a resolved decoder: its release and files, never a local path."""
    kept = {key: decoder[key] for key in ("release", "file", "bytes", "sha256", "source", "revision")}
    if "upscaler" in decoder:
        kept["upscaler"] = {key: decoder["upscaler"][key] for key in ("file", "bytes", "sha256")}
    return kept


def resolve(root: Path, value, *, verify: bool = True, diagnose: bool = True) -> dict | None:
    """The selected release as a verified file identity, or None for the pinned YuE2-Vae decoder.

    The decoder-only file is preferred; the -full file (Standard encoder plus this decoder) is accepted in its place.
    A bad preferred file is refused, never skipped for the other one. readiness() asks this same function.
    verify=False checks presence and size only, for fast request validation; jobs always verify SHA-256."""
    name = normalize(value)
    if name == STANDARD:
        return None
    if name == CHAIN:
        return _resolve_chain(root, verify=verify, diagnose=diagnose)
    base = directory(root)
    files = DECODERS[name]["files"]
    present = [base / filename for filename in files if (base / filename).exists() or (base / filename).is_symlink()]
    if not present:
        first, entry = next(iter(files.items()))
        raise FileNotFoundError(f"未找到音频解码器 {name}：请下载 {first} 放到 {base}；"
                                f"下载地址：{download_url(first)}；SHA-256：{entry['sha256']}")
    path = present[0]
    entry = files[path.name]
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"音频解码器 {name} 必须是普通文件，不接受符号链接或文件夹：{path}")
    size = path.stat().st_size
    if size != entry["size"] or (verify and sha256(path) != entry["sha256"]):
        # Health is polled frequently, including while a user is still downloading the file.
        if not diagnose:
            raise ValueError(f"音频解码器 {name} 文件大小或哈希不符")
        raise ValueError(f"音频解码器 {name} 不是发布版文件：{path}；{_diagnose(path, name)}；"
                         f"期望 SHA-256：{entry['sha256']}；重新下载：{download_url(path.name)}")
    return {"release": name, "file": f"{DIRECTORY}/{path.name}", "path": str(path), "bytes": size,
            "sha256": entry["sha256"], "source": SOURCE, "revision": REVISION, "halo_frames": HALO_FRAMES}
