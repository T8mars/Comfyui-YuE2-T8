"""Standalone BF16 export, with independent copies of unchanged components."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import uuid

import torch

from . import adapter
from .data import json_write


def patch(path, task, matrices, strength):
    prefix = "model.transformer" if task == "dit" else "model.language_model"
    with path.open("r+b") as stream:
        size = int.from_bytes(stream.read(8), "little")
        if not 1 < size < 100_000_000:
            raise ValueError("Invalid weight header")
        header = json.loads(stream.read(size))
        for layer, name, key in adapter.targets(adapter.count(matrices)):
            spec = header.get(f"{prefix}.layers.{layer}.{name}.weight")
            if not spec:
                raise ValueError(f"BF16 checkpoint missing layer {layer} projection {name}")
            start, end = spec["data_offsets"]
            expected = [matrices[key + ".b"].shape[0], matrices[key + ".a"].shape[1]]
            if (
                spec["dtype"] != "BF16"
                or spec["shape"] != expected
                or start < 0
                or end - start != 2 * expected[0] * expected[1]
            ):
                raise ValueError("Incompatible BF16 checkpoint")
            pos = 8 + size + start
            stream.seek(pos)
            raw = bytearray(stream.read(end - start))
            weight = torch.frombuffer(raw, dtype=torch.bfloat16).reshape(expected)
            merged = adapter.fused(weight, matrices, key, strength)
            stream.seek(pos)
            stream.write(merged.contiguous().view(torch.uint8).numpy().tobytes())


def export(home, models, destination, identifier, strength, entries, check=lambda: None):
    models, destination = Path(models), Path(destination)
    info, matrices = adapter.read(home, identifier)
    task = info["task"]
    target = adapter.weights(task)
    if adapter.base_hash(models, task) != info["base"]:
        raise ValueError("Adapter and base model do not match")
    if destination.exists():
        raise FileExistsError(destination)
    tmp = destination.with_name(".amf-" + uuid.uuid4().hex)
    tmp.mkdir(parents=True)
    try:
        for item in entries:
            name = item["name"]
            src, dst = models / name, tmp / name
            if name.startswith("LICENSE") and not src.exists():
                continue
            if src.stat().st_size != item["size"]:
                raise ValueError("Missing or incomplete base model: " + name)
            dst.parent.mkdir(parents=True, exist_ok=True)
            with src.open("rb") as reader, dst.open("xb") as writer:
                for chunk in iter(lambda: reader.read(16 << 20), b""):
                    check()
                    writer.write(chunk)
        patch(tmp / target, task, matrices, strength)
        receipt = dict(
            adapter=info["sha256"],
            base=info["base"],
            target=target,
            strength=strength,
            depth=info["depth"],
            merged=adapter.base_hash(tmp, task),
        )
        json_write(tmp / "amf-merge.json", receipt)
        check()
        tmp.rename(destination)
        return str(destination)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
