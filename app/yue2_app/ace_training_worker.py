"""Local ACE LoRA jobs. Invoked by the Studio queue with the packaged ACE interpreter."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import uuid

from . import ace_config as ace
from .ace_training import identifier, storage
from .io import within, atomic_json
from .worker_common import JobContext, configure_environment


def transcribe(root, c, req, ctx):
    from vendor.ace_flash.engine.acemusic.finetune.data import digest

    pairs, refs = list(req["pairs"]), {}
    records = req["recordings"]
    for i, item in enumerate(records):
        ctx.progress("ace_transcribe", i, len(records))
        src = within(root / "uploads", Path(item["path"]))
        sid = c.reference_audio(src.read_bytes())
        ctx.check_cancelled()
        result = c.score(sid)
        abc = result["abc"].strip()
        if not abc:
            raise ValueError(f"第 {i+1} 首未得到乐谱，请先检查原曲音频")
        def tag(name, fallback):
            m = re.search(r"(?m)^" + name + r":[ \t]*(.+)$", abc)
            return m[1].strip() if m else fallback
        bpm = re.search(r"(\d+)\s*$", tag("Q", ""))
        meter = tag("M", "4/4").split("/")[0]
        key = tag("K", "C").split()[0]
        key = key[:-1] + " minor" if key.endswith("m") else key + " major"
        lines = [f"caption: {item['caption']}", f"duration: {round(result['seconds'])}",
                 "keyscale: " + key, "timesignature: " + meter]
        if bpm:
            lines.insert(0, "bpm: " + bpm[1])
        if not item["lyrics"]:
            lines.insert(-1, "language: zxx")
        pairs.append(dict(caption=item["caption"], lyrics=item["lyrics"], plan="\n".join(lines), abc=abc, song=sid))
        refs[digest(abc.encode())[:32]] = sid
    if records:
        c.release(force=True)
    return pairs, refs


def train(root, c, ctx, req, out):
    from vendor.ace_flash.amf import training
    from vendor.ace_flash.engine.acemusic.finetune import trainer, data

    home = training.home(c)
    models = Path(os.environ["AMF_MODELS"])
    ctx.update("ace_dataset")
    if req["recordings"] and req["task"] != "abc":
        from vendor.ace_flash.engine.acemusic.finetune import recordings
        tracks = [dict(item, path=str(within(root / "uploads", Path(item["path"])))) for item in req["recordings"]]
        ds = recordings.prepare(home, models, req["task"], tracks, req["rights"], req["validation"],
                                req["seed"], req["device"], check=ctx.check_cancelled,
                                progress=lambda phase, i, total: ctx.progress("ace_encode_" + phase, i, total))
    else:
        pairs, refs = transcribe(root, c, req, ctx)
        ds = data.prepare(home, req["task"], training.sources(" ".join(req["sessions"]), c.store.get, c.store.directory),
                          req["rights"], req["validation"], req["seed"], pairs, models, ctx.check_cancelled)
        if refs:
            atomic_json(home / "datasets" / ds["dataset"] / "references.json", refs)
    def progress(event):
        ctx.check_cancelled()
        phase = event["stage"]
        if phase == "training" and event.get("micro", 0):
            return
        step = event.get("step", 0)
        state = dict(completed=step, total=req["steps"], progress=step / req["steps"])
        if "loss" in event:
            state["train_loss"] = event["loss"]
        ctx.update("ace_fit_" + ("training" if phase == "step" else phase), **state)
    params = {k: req[k] for k in ("steps", "rank", "accumulation", "lr", "seed", "device")}
    params.update({k:req[k] for k in ("layers","save_every","patience","min_delta") if k in req})
    info = trainer.train(home, models, ds["dataset"], progress=progress, **params)
    key = info["adapter"]
    for uid in {key, *(cp["adapter"] for cp in info["checkpoints"])}:
        ctx.check_cancelled()
        for ext in (".safetensors", ".json"):
            shutil.copyfile(home / "adapters" / (uid + ext), out / (uid + ext))
    return dict(dataset=ds, **{k: info[k] for k in ("adapter", "task", "before", "after", "selected_step", "steps",
                "layers", "rank", "selection", "stopped_early", "completed_steps", "checkpoints",
                "validation_improved", "validation_songs", "validation_wins", "peak_mib", "trials")})


def compare(c, ctx, req, out, info):
    import numpy as np
    import soundfile as sf
    from vendor.ace_flash.amf.sheet import preview
    from vendor.ace_flash.amf.training import home
    from vendor.ace_flash.engine.acemusic.finetune import compare as ab, data
    path = home(c)
    folder, ds = data.dataset(path, info["dataset"])
    ctx.update("ace_audition")
    x, y, report = ab.paired(path, Path(os.environ["AMF_MODELS"]), req["adapter"], req["strength"],
                             req["seed"], req["device"], split=req["split"], index=req["index"],
                             seconds=req["seconds"], steps=req["steps"], check=ctx.check_cancelled)
    rev = secrets.randbits(1)
    row = next(r for r in ds["rows"] if r["id"] == report["song"])
    report.update(comparison=uuid.uuid4().hex, caption=row["caption"])
    if rev and report.get("output_seconds"):
        report["output_seconds"].reverse()
    ctx.update("ace_export")
    refs = ace.read(folder / "references.json", {})
    sid = identifier(refs.get(row["id"], row["id"]))
    pcm = c.store.directory(sid) / "audio.f32"
    local = data.child(folder, sid, ".flac")
    if row.get("encoder") == "recording_v1" and local.is_file():
        if req["seconds"]:
            reference, rate = sf.read(local, frames=48000 * req["seconds"], dtype="float32")
            sf.write(out / "reference.flac", reference, rate, subtype="PCM_24")
        else:
            shutil.copyfile(local, out / "reference.flac")
        report["reference"] = "训练录音参考" if req["split"] == "train" else "验证录音参考"
    elif pcm.is_file() and not pcm.is_symlink():
        frames = np.fromfile(pcm, dtype="<f4", count=48000 * 2 * req["seconds"] or -1).reshape(-1, 2)
        if len(frames):
            sf.write(out / "reference.flac", np.clip(frames, -1, 1), 48000, subtype="PCM_24")
            report["reference"] = "录音参考"
    if info["task"] != "abc":
        report["common_gain"] = 1 / max(1., float(x.abs().max()), float(y.abs().max()))
    values = list(zip(("A", "B"), (y, x) if rev else (x, y)))
    if info["task"] == "abc":
        values.append(("score", row["abc"]))
    for label, value in values:
        ctx.check_cancelled()
        if info["task"] == "abc":
            (out / (label + ".abc")).write_text(value, encoding="utf8")
            try:
                stats = {}
                _, audio, _ = preview(value, "piano roll", 1, metrics=stats)
                if not stats["notes"]:
                    raise ValueError("乐谱没有可播放的音符")
                report[label + "_stats"] = stats
                bars = f'{stats["measures"]} 小节 · ' if stats["measures"] else ""
                report[label + "_summary"] = bars + f'{stats["beats"]:g} 个四分音符时值 · {stats["notes"]} 音符 · {stats["seconds"]:.1f} 秒'
            except ValueError as exc:
                report[label + "_error"] = str(exc).splitlines()[0]
                continue
            rate = audio["sample_rate"]
            samples = audio["waveform"][0].T[:rate * req["seconds"] or None]
        else:
            samples, rate = value * report["common_gain"], 48000
        sf.write(out / (label + ".flac"), samples.contiguous().numpy(), rate, subtype="PCM_24")
    if info["task"] == "abc" and report.get("score_stats"):
        beats = report["score_stats"]["beats"]
        bars = report["score_stats"]["measures"]
        if any(abs(stats["beats"] - beats) > 0.25 or (bars and stats["measures"] != bars)
               for k in ("A", "B") if (stats := report.get(k + "_stats"))):
            report["warning"] = "有版本的小节数或总拍数与目标乐谱不符，请检查是否提前结束、重复或漏拍。"
    (path / "comparisons").mkdir(parents=True, exist_ok=True)
    data.json_write(path / "comparisons" / (report["comparison"] + ".json"), dict(report, adapted="A" if rev else "B"))
    return report


def run(root, ctx):
    configure_environment(root)
    ace.worker_environment(root)
    job = ace.read(ctx.job_dir / "job.json")
    req = job["request"]
    out = ctx.job_dir / "artifacts"
    out.mkdir(exist_ok=True)
    ctx.update("ace_loading")
    ctx.check_cancelled()
    from vendor.ace_flash.amf.controller import Controller
    from vendor.ace_flash.amf import training
    from vendor.ace_flash.engine.acemusic.finetune import adapter

    c = Controller(root / "userdata/ace/library")
    try:
        if job["kind"] == "ace_train":
            result = train(root, c, ctx, req, out)
        else:
            info, _ = adapter.read(storage(root), req["adapter"], req["checksum"])
            if job["kind"] == "ace_compare":
                result = compare(c, ctx, req, out, info)
            else:
                ctx.update("ace_export")
                result = dict(merged=training.merge(c, req["adapter"], req["strength"], "auto", ctx.check_cancelled))
    finally:
        try:
            c.release(force=True)
        finally:
            c.store.close()
    ctx.finish(result=result, committed=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--job-dir", type=Path, required=True)
    args = parser.parse_args()
    context = JobContext(args.job_dir)
    try:
        run(args.root, context)
    except Exception as exc:
        context.fail(exc)
        raise SystemExit(1)

