"""YuE2 backbone identities. The original four-file bundle remains immutable."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from .model_verify import PINNED_MODELS, pinned_entries, sha256
from .settings import model_directory

DEFAULT = "YuE2-3B"
FTW = "YuE2-RS-FTW-4.6B_v2"
TW = "YuE2-3B-RS-TW-2.0x0.75"
VAE = "YuE2-Vae"
DEPTH = {DEFAULT: 28, FTW: 38, TW: 28}
FTW_PIN = {
    "source": "goldhub/" + FTW,
    "revision": "989cd2a56cdf68c3c4eb0da0831c5e0cdafa1f59",
    "file": FTW + "/model.safetensors",
    "size": 9274907648,
    "sha256": "931726c912d105c115645e6428e49fd53b5c878eff212796212dd2e9ecceadca",
}
# A merge of fine-tuned weights into YuE2-3B: the same 28 layers and configuration files, different weights.
TW_PIN = {
    "source": "goldhub/YuE2-RS-Finetunes",
    "revision": "1543b79caff4c7b9a951ec9dbd07f91cc2d84abc",
    "file": TW + "/model.safetensors",
    "size": 7261442488,
    "sha256": "b15e9960634884079ba74093d7e82fd0d5e3c8e9995c1e12206bf818dac508d3",
}
# Backbones outside the original bundle carry their own identity.
STANDALONE = {FTW: FTW_PIN, TW: TW_PIN}
CONFIG = {
    DEFAULT: "ad3477bbef890bf98ae196c1e4b44779494a6231c4ab66f32708eabadf265329",
    FTW: "8661be8f01a6b4a62de1cf14e6c29d322d1e58f916487041a74446d41955b716",
    TW: "ad3477bbef890bf98ae196c1e4b44779494a6231c4ab66f32708eabadf265329",
    VAE: "f0191bb9694009956de44e0c361a6f1334760be4c8f848e599bde242a54a0970",
}
VOCAB = "b2b1b8dfb5cc5f024bafc373121c6aba3f66f9a5a0269e243470a1de16a33186"
PRESET = "203830cebde6e3644eb291925362990d198e66c3b6006cd11f1aaa21904bcc61"


def selected(request: dict) -> str:
    name = request.get("yue2_model", DEFAULT)
    if not isinstance(name, str) or name not in DEPTH:
        raise ValueError("无效的 YuE2 底模，请选择 " + "、".join(DEPTH))
    return name


def pin(name: str) -> dict:
    return STANDALONE[name] if name in STANDALONE else PINNED_MODELS[name]


def provenance(root: Path, name: str, *, vae: bool) -> dict:
    """Allow a standalone backbone + VAE. Never weaken a supplied bundle manifest."""
    manifest_path = model_directory(root.resolve(), strict=True) / "MODEL_MANIFEST.json"
    keys = ([name] if name not in STANDALONE else []) + ([VAE] if vae else [])
    if manifest_path.exists() or name == DEFAULT:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        if not isinstance(manifest, dict):
            raise ValueError(f"模型清单格式错误 {manifest_path}")
        models = pinned_entries(manifest, keys) if keys else {}
    else:
        models = {k: pin(k).copy() for k in keys}
    if name in STANDALONE:
        models[name] = STANDALONE[name].copy()
    return {"bundle": "t8star/YuE2-Comfy" if name == DEFAULT else pin(name)["source"], "models": models}


@lru_cache(maxsize=64)
def _small_hash(path: Path, stamp: int, size: int) -> str:
    return sha256(path)


def _file(directory: Path, filename: str, expected: str | None = None) -> Path:
    file = directory / filename
    if not file.is_file() or file.is_symlink():
        raise ValueError(f"缺少有效文件 {file}")
    stat = file.stat()
    if stat.st_size <= 0 or (expected and (stat.st_size > 8 * 1024**2 or
            _small_hash(file, stat.st_mtime_ns, stat.st_size) != expected)):
        raise ValueError(f"文件损坏或版本不符，请重新下载 {file}")
    return file


def inspect_files(models: Path, name: str, *, full: bool = False) -> dict:
    directory = models / name
    if not directory.is_dir() or directory.resolve().parent != models.resolve():
        raise ValueError(f"未安装 {name}，请检查目录 {directory}")
    weight = _file(directory, "model.safetensors")
    expected = pin(name)
    if weight.stat().st_size != expected["size"]:
        raise ValueError(f"{name} 权重大小不符，请检查版本和下载完整性 {weight}")
    _file(directory, "config.json", CONFIG[name])
    if name != VAE:
        _file(directory, "qwen.tiktoken", VOCAB)
        _file(directory, "yue2_generation_config.json", PRESET)
        if (directory / "pipeline.json").exists():
            raise ValueError(f"请使用原版模型目录，不支持二次重定向 {directory}")
    else:
        _file(directory, "modeling_vae.py")
    declared = directory / "weights_manifest.json"
    if declared.exists():
        _file(directory, declared.name)
        if declared.stat().st_size > 1024 * 1024:
            raise ValueError(f"权重清单过大 {declared}")
        info = json.loads(declared.read_text(encoding="utf-8-sig"))
        if not isinstance(info, dict) or info.get("files") != {
                "model.safetensors": {"sha256": expected["sha256"], "bytes": expected["size"]}}:
            raise ValueError(f"{name} 权重清单版本不符 {declared}")
    if full and sha256(weight) != expected["sha256"]:
        raise ValueError(f"{name} 权重 SHA-256 不符，请检查版本并重新下载 {weight}")
    return {"file": expected["file"], "sha256": expected["sha256"], "bytes": expected["size"]}


def generation_catalog(root: Path) -> dict:
    directory = model_directory(root, strict=False)
    result = catalog(directory)
    for name, item in result.items():
        if item["ready"]:
            try:
                provenance(root, name, vae=True)
            except (ValueError, OSError) as exc:
                item.update(ready=False, error=f"请检查 {directory / 'MODEL_MANIFEST.json'}，{exc}")
    return result


def catalog(models: Path) -> dict:
    """Fast health probe. Actual weight bytes are checked before inference."""
    result = {}
    for name, depth in DEPTH.items():
        item = {"layers": depth, "path": str(models / name), "ready": False,
                "sha256": pin(name)["sha256"], "error": ""}
        try:
            inspect_files(models, name)
            inspect_files(models, VAE)
        except (OSError, ValueError, RuntimeError) as exc:
            item["error"] = str(exc)
        else:
            item["ready"] = True
        result[name] = item
    return result


def require_available(ready: dict, name: str) -> None:
    if "yue2_models" in ready:
        item = ready["yue2_models"][name]
        if not item["ready"]:
            raise ValueError(item["error"] or f"底模不可用 {name}")


def check_adapter(name: str, metadata: dict) -> None:
    if not isinstance(metadata, dict) or selected(metadata) != name:
        raise ValueError(f"歌曲风格 LoRA 的训练底模与 {name} 不一致，请更换底模或取消 LoRA")
    base = metadata.get("base")
    models = base.get("models") if isinstance(base, dict) else None
    entry = models.get(name) if isinstance(models, dict) else None
    if base is not None and (not isinstance(entry, dict) or entry.get("sha256") != pin(name)["sha256"]):
        raise ValueError(f"LoRA 与 {name} 权重指纹不一致")
    if name != DEFAULT and metadata.get("nar_companion_sha256"):
        raise ValueError(f"{name} 不能使用原 3B 的声学配套权重")
