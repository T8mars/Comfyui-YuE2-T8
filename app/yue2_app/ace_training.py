"""ACE training requests. Keep Torch out of the HTTP process."""
from __future__ import annotations

import json
import re
import sqlite3
import uuid
from contextlib import closing
from pathlib import Path

from .ace_config import read
from .io import atomic_json, within


def library(root):
    return within(root / "userdata", root / "userdata/ace/library")


def storage(root):
    folder = library(root)
    return within(folder, folder / "training")


def identifier(key):
    if not isinstance(key, str) or not re.fullmatch("[a-f0-9]{32}", key):
        raise ValueError("请选择有效的存档或 LoRA")
    return key


def report(root, key):
    home = storage(root)
    p = within(home, home / "adapters" / (identifier(key) + ".json"))
    info = read(p, {})
    if (info.get("adapter") != key or info.get("task") not in ("abc", "music", "dit")
            or not within(home, p.with_suffix(".safetensors")).is_file()):
        raise ValueError("所选 LoRA 不存在或不完整，请刷新列表")
    return info


def inventory(root):
    base = library(root)
    db = base / "amf.sqlite"
    sessions, adapters = [], []
    if db.is_file():
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=3)) as con:
            for (raw,) in con.execute("SELECT data FROM song ORDER BY rowid DESC"):
                j = json.loads(raw)
                ckpt = j.get("checkpoint") or ""
                if (j.get("status") != "complete" or not re.fullmatch(r"compute-[a-f0-9]{32}\.npz", ckpt)
                        or not (base / "versions" / identifier(j["id"]) / ckpt).is_file()):
                    continue
                opts = j.get("options") or {}
                tasks = ["music", "dit"] if j.get("token_count") else []
                if j.get("abc") and not (j.get("source") or opts.get("score") or opts.get("abc_prefix")):
                    tasks.append("abc")
                if tasks:
                    sessions.append(dict(id=j["id"], tasks=tasks, depth=opts.get("loop_depth", 2),
                                         seconds=round(j.get("samples", 0) / 48000, 1),
                                         title=(opts.get("caption") or "ACE")[:100]))
    home = storage(root)
    for path in (home / "adapters").glob("*.json"):
        try:
            d = report(root, path.stem)
            counts = {"train": 0, "validation": 0}
            ds = within(home, home / "datasets" / identifier(d["dataset"]) / "manifest.json")
            if ds.exists():
                meta = read(ds, {})
                counts = {name: meta.get(name, 0) for name in counts}
            adapters.append(dict(id=path.stem, task=d["task"], rank=d["rank"], depth=d["depth"], step=d["selected_step"],
                                 layers=d.get("layers",1), selection=d.get("selection"), run_id=d.get("run_id"),
                                 timestamp=path.stat().st_mtime, improved=d.get("validation_improved"), **counts))
        except (ValueError, KeyError, OSError):
            continue
    return dict(sessions=sessions, adapters=sorted(adapters, key=lambda x: -x["timestamp"]))


def number(req, key, default, low, high):
    value = req.get(key, default)
    if type(value) not in (float, int) or (type(default) is int and type(value) is not int) or not low <= value <= high:
        raise ValueError(f"{key} 需在 {low} 到 {high} 之间")
    return value


def runtime(root, kind, request, cfg, score):
    key = request["adapter"]
    info = report(root, key)
    task = info["task"]
    if (kind == "ace_plan" or (kind == "ace_score" and task != "abc") or (task == "abc" and score)):
        raise ValueError("该任务不会使用选定的 LoRA，请移除 LoRA 或更改任务。旋律 LoRA 需要自动作曲。")
    if request.get("adapter_aux"):
        aux = report(root, request["adapter_aux"])
        if kind == "ace_score" or task == "dit" or aux["task"] != "dit":
            raise ValueError("第二个 LoRA 仅可搭配音乐或写谱权重，且必须是声学权重")
        cfg["lora_aux"] = dict(id=request["adapter_aux"], task="dit", sha256=aux["sha256"],
                               strength=number(request, "strength_aux", 1.0, 0, 2))
    cfg.update(runtime="transformers", precision="bf16", loop_depth=info["depth"],
               staged=True, low_vram=True, drafter=False,
               lora=dict(id=key, task=task, sha256=info["sha256"],
                         strength=number(request, "strength", 1.0, 0, 2)))


def normalize(root, kind, req, base, check):
    if not check["runtime"]["engine"] or not check["precisions"]["bf16"]["ready"]:
        raise ValueError("ACE 训练需要引擎和完整 BF16 模型，请在模型设置中检查")
    device = req.get("device", "cuda:0")
    if device != "cpu" and not re.fullmatch(r"cuda:[0-9]{1,2}", device):
        raise ValueError("请选择 CPU 或 NVIDIA 显卡")
    base.update(device=device, seed=number(req, "seed", 42, 0, 0xffffffff))
    if kind != "ace_train":
        key = req.get("adapter")
        d = report(root, key)
        base.update(adapter=key, checksum=d["sha256"], strength=number(req, "strength", 1.0, 0.01, 2))
        if kind == "ace_merge":
            return base
        split = req.get("split", "validation")
        if split not in ("train", "validation"):
            raise ValueError("请选择训练集或验证集")
        if d["task"] == "abc" and not check["runtime"]["notation"]:
            raise ValueError("请先安装记谱组件")
        return dict(base, split=split, index=number(req, "index", 0, 0, 100000),
                    seconds=number(req, "seconds", 12, 0, 600), steps=number(req, "steps", 15, 2, 50))
    task = req.get("task")
    rights = req.get("rights", "")
    if req.get("confirmed") is not True or not isinstance(rights, str) or not 1 <= len(rights.strip()) <= 1000:
        raise ValueError("请确认有权使用所选内容训练，并记录素材来源和授权范围")
    ids, records, pairs = (req.get(k, []) for k in ("sessions", "recordings", "pairs"))
    if (task not in ("abc", "music", "dit") or not all(isinstance(x, list) for x in (ids, records, pairs))
            or not 1 <= len(ids) + len(records) + len(pairs) <= 128):
        raise ValueError("请选择 1 至 128 个有效样本")
    if pairs and task != "abc":
        raise ValueError("ABC 乐谱只适用于旋律训练")
    if records and task != "abc":
        if ids:
            raise ValueError("整曲录音和 ACE 存档请分批训练，避免混合估算码和原生码")
        if req.get("personal_research") is not True:
            raise ValueError("请先确认录音编码组件仅供个人非商业研究")
        from vendor.ace_flash.engine.acemusic.finetune.recording_assets import missing
        if missing(check["models"], task, verify=False):
            raise ValueError("请先安装整曲录音研究组件，见整合包根目录使用说明")
    if records and task == "abc" and not check["runtime"]["transcription"]:
        raise ValueError("外部录音需要 SheetSage2 转谱组件")
    recording_files = []
    for item in records:
        if not isinstance(item, dict):
            raise ValueError("录音参数错误")
        path = within(root / "uploads", Path(item.get("path", "")))
        if (not path.is_file() or path.suffix.lower() not in {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac"}
                or path.stat().st_size > 300_000_000):
            raise ValueError("请选择 300 MB 内的录音")
        if task != "abc" and path.suffix.lower() not in {".wav", ".flac", ".mp3", ".ogg"}:
            raise ValueError("整曲训练支持 WAV、FLAC、MP3 或 OGG，建议使用无损立体声")
        if any(not isinstance(item.get(k, ""), str) for k in ("caption", "lyrics", "song")):
            raise ValueError("请检查风格、歌词与曲名")
        caption = item.get("caption", "").strip()
        lyrics = item.get("lyrics", "").strip()
        if not caption or len(caption + lyrics) > 4096:
            raise ValueError("请逐首填写风格说明，风格和歌词合计不能超过 4096 字")
        entry = dict(path=str(path), caption=caption, lyrics=lyrics)
        if task != "abc":
            from vendor.ace_flash.engine.acemusic.finetune.recordings import score_fields
            abc, bpm, meter, key = score_fields(item)
            if abc or bpm or meter or key:
                entry.update(abc=abc, bpm=bpm, timesignature=meter, keyscale=key or "")
            entry["song"] = item.get("song", "").strip().casefold()[:180]
        recording_files.append(entry)
    for pair in pairs:
        if not isinstance(pair, dict) or any(not isinstance(pair.get(k), str) for k in ("caption", "plan", "abc")):
            raise ValueError("乐谱条目需要 caption、plan 和 abc")
    if type(req.get("rank", 8)) is not int or req.get("rank", 8) not in (8, 16, 32, 64):
        raise ValueError("LoRA 秩只能为 8、16、32 或 64")
    layers = number(req, "layers", 1, 1, 8)
    if layers not in (1, 4, 8):
        raise ValueError("请选择末尾 1、4 或 8 层")
    patience = number(req, "patience", 0, 0, 10000)
    if patience and (len(records)+len(pairs)+len(ids)<2 or not req.get("validation", .25)):
        raise ValueError("早停需要至少两首独立歌曲，并设置大于零的验证集占比")
    return dict(base, layers=layers, save_every=number(req, "save_every", 0, 0, 10000), patience=patience,
                min_delta=number(req,"min_delta",0.0,0,100), rights=rights.strip(), task=task, sessions=list(dict.fromkeys(identifier(k) for k in ids)),
                recordings=recording_files, pairs=pairs, rank=req.get("rank", 8),
                lr=number(req, "lr", .0003, 1e-7, .01), steps=number(req, "steps", 40, 1, 10000),
                accumulation=number(req, "accumulation", 1, 1, 64), validation=number(req, "validation", .25, 0, .5))


def rate(root, data):
    key = identifier(data.get("comparison"))
    home = storage(root)
    path = within(home, home / "comparisons" / (key + ".json"))
    original = read(path, {})
    vote = data.get("preference")
    if original.get("adapted") not in ("A", "B") or vote not in ("A", "B", "tie"):
        raise ValueError("请选择有效的盲听结果")
    result = dict(comparison=key, preference=vote, adapted=original["adapted"])
    atomic_json(path.with_name(uuid.uuid4().hex + ".rating.json"), result)
    return result

