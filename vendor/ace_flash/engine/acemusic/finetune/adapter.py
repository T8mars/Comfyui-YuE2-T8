"""Small, validated ACE-only LoRA files. Never modify mapped weights in place."""

from __future__ import annotations

from functools import lru_cache
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import uuid

from safetensors import safe_open
from safetensors.torch import save_file
import torch
from torch import nn
from torch.nn import functional as F

from .data import child, digest, MODEL, TASKS

PROJECTIONS = ("self_attn.q_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.down_proj")
RANKS = (8, 16, 32, 64)
LAYER_COUNTS = (1, 4, 8)
LINEAR_PROJECTIONS = ("linear_attn.out_proj", "mlp.down_proj")


def targets(layers):
    # Physical blocks 16..23 are past the repeated core for all Flash depths.
    if type(layers) is not int or layers not in LAYER_COUNTS:
        raise ValueError("Choose the last 1, 4 or 8 physical layers")
    for physical in range(24 - layers, 24):
        names = PROJECTIONS if physical % 4 == 3 else LINEAR_PROJECTIONS
        for name in names:
            key = name if layers == 1 else f"layers.{physical}.{name}"
            yield physical, name, key


def count(matrices):
    for n in LAYER_COUNTS:
        if set(matrices) == {key + suffix for _, _, key in targets(n) for suffix in (".a", ".b")}:
            return n
    raise ValueError("Unexpected or incomplete LoRA layers")


def modules(model, task, layers):
    if hasattr(model, "blocks"):
        blocks = model.blocks  # native BF16 runner, before it packs QKV
    else:
        blocks = (model.transformer if task == "dit" else model.model).layers
    if len(blocks) < layers:
        raise ValueError("LoRA needs more physical blocks than this model has")
    for physical, name, key in targets(layers):
        block = blocks[physical - 24]
        parent, attr = name.split(".")
        yield getattr(block, parent), attr, key


def weights(task):
    return "dit/weights.safetensors" if task == "dit" else "lm/model.safetensors"


@lru_cache(maxsize=16)
def _sha(path, size, mtime):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def base_hash(models, task):
    path = (Path(models) / weights(task)).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"ACE LoRA requires BF16 weights. Missing {path}")
    st = path.stat()
    return _sha(path, st.st_size, st.st_mtime_ns)


def layer(model, task):
    # The final physical block is visited once at every supported Flash depth.
    return (model.transformer if task == "dit" else model.model).layers[-1]


class LowRank(nn.Module):
    def __init__(self, base, rank, generator):
        super().__init__()
        self.base = base.requires_grad_(False)
        device = base.weight.device
        a = torch.empty(rank, base.in_features, device=device, dtype=torch.float32)
        self.a = nn.Parameter(nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=generator))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=device, dtype=torch.float32))

    def forward(self, x):
        # alpha = rank. Keep small factors and optimizer state in FP32.
        return self.base(x) + F.linear(F.linear(x.float(), self.a), self.b).to(x.dtype)


def attach(model, task, rank, seed, layers=1):
    if type(rank) is not int or rank not in RANKS:
        raise ValueError("Expected rank 8, 16, 32 or 64")
    items = list(modules(model, task, layers))
    model.requires_grad_(False)
    gen = torch.Generator(device=next(model.parameters()).device).manual_seed(seed)
    factors = {}
    for parent, attr, name in items:
        module = LowRank(getattr(parent, attr), rank, gen)
        setattr(parent, attr, module)
        factors.update({name + ".a": module.a, name + ".b": module.b})
    return factors


@contextmanager
def deployment_weights(model, task, factors):
    """Evaluate rounded projections and restore even after cancellation."""
    original = []
    try:
        with torch.no_grad():
            for parent, attr, key in modules(model, task, count(factors)):
                module = getattr(parent, attr)
                projection = module.base
                original.append((parent, attr, module, projection.weight))
                projection.weight = nn.Parameter(fused(projection.weight, factors, key, 1), requires_grad=False)
                setattr(parent, attr, projection)
        yield
    finally:
        for parent, attr, module, weight in original:
            module.base.weight = weight
            setattr(parent, attr, module)


def save(home, factors, info):
    identifier = uuid.uuid4().hex
    path = child(Path(home) / "adapters", identifier, ".safetensors")
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {k: v.detach().float().cpu().contiguous() for k, v in factors.items()}
    if not all(torch.isfinite(t).all() for t in tensors.values()):
        raise ValueError("Non-finite LoRA weights")
    layers = count(tensors)
    if info.get("layers", layers) != layers:
        raise ValueError("Mismatched LoRA layer count")
    info = dict(info, layers=layers)
    tmp = path.with_suffix(".tmp")
    try:
        save_file(
            tensors, str(tmp), metadata={"amf": json.dumps(dict(info, format=1 if layers == 1 else 2, model=MODEL))}
        )
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return identifier


def read(home, identifier, checksum=None):
    path = child(Path(home) / "adapters", identifier, ".safetensors")
    if path.stat().st_size > 96 << 20:
        raise ValueError("Unexpected adapter size")
    actual = digest(path.read_bytes())
    if checksum and actual != checksum:
        raise ValueError("LoRA changed since selection")
    with safe_open(str(path), framework="pt", device="cpu") as archive:
        info = json.loads((archive.metadata() or {}).get("amf", "{}"))
        if (
            not isinstance(info, dict)
            or type(info.get("layers", 1)) is not int
            or info.get("layers", 1) not in LAYER_COUNTS
            or info.get("format") != (1 if info.get("layers", 1) == 1 else 2)
            or type(info.get("rank")) is not int
            or info.get("model") != MODEL
            or info.get("rank") not in RANKS
            or info.get("depth") not in (1, 2, 3)
            or info.get("task") not in TASKS
            or count(archive.keys()) != info.get("layers", 1)
        ):
            raise ValueError("Not an ACE Flash LoRA")
        matrices = {key: archive.get_tensor(key) for key in archive.keys()}
    for key, value in matrices.items():
        if (
            value.dtype != torch.float32
            or value.ndim != 2
            or value.shape[0 if key.endswith(".a") else 1] != info["rank"]
            or not torch.isfinite(value).all()
        ):
            raise ValueError(f"Invalid LoRA matrix {key}")
    return dict(info, layers=info.get("layers", 1), sha256=actual), matrices


def fused(weight, matrices, key, strength):
    if not math.isfinite(strength) or not -2 <= strength <= 2:
        raise ValueError("LoRA strength must be in [-2, 2]")
    a, b = matrices[key + ".a"], matrices[key + ".b"]
    if (b.shape[0], a.shape[1]) != tuple(weight.shape):
        raise ValueError("LoRA projection shape mismatch")
    if strength == 0:
        return weight
    result = torch.addmm(weight.float(), b.to(weight.device), a.to(weight.device), alpha=strength).to(weight.dtype)
    if not torch.isfinite(result).all():
        raise ValueError("Non-finite merged projection")
    return result


@torch.no_grad()
def apply(model, task, matrices, strength):
    for parent, attr, key in modules(model, task, count(matrices)):
        proj = getattr(parent, attr)
        if strength:
            proj.weight = nn.Parameter(fused(proj.weight, matrices, key, strength), requires_grad=False)


def apply_runtime(args, model, kind):
    picks = [args.config.get(name) for name in ("lora", "lora_aux")]
    active = [cfg for cfg in picks if cfg and (cfg["task"] == "dit") == (kind == "dit")]
    if len(active) > 1:
        raise ValueError("Select one language and one acoustic adapter")
    config = active[0] if active else None
    if not config:
        return
    info, matrices = read(args.out / "training", config["id"], config["sha256"])
    if info["task"] != config["task"] or info["base"] != base_hash(args.models, info["task"]):
        raise ValueError("Adapter and base model do not match")
    if kind == "lm" and args.config["loop_depth"] != info["depth"]:
        raise ValueError("Adapter loop depth mismatch")
    apply(model, info["task"], matrices, config["strength"])
