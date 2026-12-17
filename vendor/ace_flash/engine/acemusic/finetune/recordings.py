"""Whole stereo recordings for experimental Music and DiT training, without an ACE session."""

from __future__ import annotations

import gc
import importlib.util
import math
from pathlib import Path
import re
import shutil
import sys
import types
import uuid

import numpy as np

from . import data, recording_assets
from ..lm import contract


def audio48(recording):
    """Use the whole recording. Only zero-pad the final fraction of a music frame."""
    import soundfile as sf
    import torch

    if "audio" in recording:
        audio = recording["audio"]
        x, rate = audio["waveform"], audio["sample_rate"]
        if x.ndim != 3 or x.shape[0] != 1:
            raise ValueError("One ComfyUI AUDIO per recording is required")
        x = x[0].detach().float().cpu()
    else:
        with sf.SoundFile(str(recording["path"])) as f:
            rate = f.samplerate
            if f.channels not in (1, 2) or not 8000 <= rate <= 192000 or not rate <= len(f) <= rate * 600:
                raise ValueError("请使用 1 至 600 秒的单声道或立体声录音")
            x = torch.from_numpy(f.read(always_2d=True, dtype="float32").T.copy())
    if (
        type(rate) is not int
        or not 8000 <= rate <= 192000
        or x.shape[0] not in (1, 2)
        or not rate <= x.shape[-1] <= rate * 600
        or not torch.isfinite(x).all()
    ):
        raise ValueError("Expected 1–600 seconds of finite mono or stereo audio")
    if rate != 48000:
        from torchaudio.functional import resample

        if math.gcd(rate, 48000) < 10:
            raise ValueError("Please resample this nonstandard sample rate to 48 kHz")
        x = resample(x, rate, 48000)
    if x.shape[0] == 1:
        x = x.repeat(2, 1)
    if x.mean(0).std().item() < 1e-5:
        raise ValueError("录音静音或单声道混合后无信号")
    count = x.size(1)
    x = x / max(1.0, x.abs().max().item())
    return torch.nn.functional.pad(x, (0, (-count) % 1920)).contiguous(), count


def annotated(item):
    genre, lyrics = item["caption"], item.get("lyrics", "")
    if not isinstance(genre, str) or not isinstance(lyrics, str) or not genre.strip() or len(genre + lyrics) > 4096:
        raise ValueError("Supply a style description and optional synchronized lyrics (4096 characters total)")
    genre, lyrics = genre.strip(), lyrics.strip()
    if any(tag in genre + lyrics for tag in ("<|", "<think>", "</think>", "<abc>", "</abc>")):
        raise ValueError("Do not include model control markers in recording labels")
    if contract.is_instrumental_lyric(lyrics):
        lang = "zxx"
    elif re.search(r"[\u4e00-\u9fff]", lyrics):
        lang = "zh"
    else:
        lang = item.get("language", "en")
    return genre, lyrics, lang


def score_fields(item):
    """Validate optional score metadata without loading Torch or the encoder."""
    abc = item.get("abc", "")
    key = item.get("keyscale", "")
    if not isinstance(abc, str) or not isinstance(key, str):
        raise ValueError("Expected ABC and key as plain text")
    abc = abc.strip().lstrip("\ufeff").replace("\r\n", "\n")
    key = key.strip()
    if (
        len(key) > 32
        or len(abc) > 100000
        or any(x in abc + key for x in ("<|", "<think>", "</think>", "<abc>", "</abc>", "\x00"))
    ):
        raise ValueError("Invalid or oversized ABC score")
    bpm = item.get("bpm")
    meter = item.get("timesignature")
    if bpm is not None and (type(bpm) is not int or not 0 <= bpm <= 400):
        raise ValueError("BPM must be an integer from 1 to 400, or 0 for auto")
    if meter is not None and (type(meter) is not int or not 0 <= meter <= 32):
        raise ValueError("Expected a time signature numerator or 0 for auto")
    if key and not re.fullmatch(r"[A-Ga-g][#b]?(?: (?:major|minor)|m)?", key, re.I):
        raise ValueError("Use a key such as C minor, G major or F#m")
    if abc:
        if not re.search(r"(?m)^K:\s*\S", abc) or not re.search(
            r"[A-Ga-g]", re.sub(r'"[^"\n]*"|(?m:^\s*[A-Za-z]:[^\n]*|%[^\n]*)', "", abc)
        ):
            raise ValueError("ABC requires a K: header and music notes")
        tempo = re.search(r"(?m)^Q:\s*(?:1/4\s*=\s*)?(\d+)\s*$", abc)
        time = re.search(r"(?m)^M:\s*(\d+)\s*/\d+", abc)
        root = re.search(r"(?m)^K:\s*([A-Ga-g][b#]?)(m(?:in(?:or)?)?|maj(?:or)?)?\s*$", abc)
        if not bpm and tempo:
            bpm = int(tempo[1])
        if not meter and time:
            meter = int(time[1])
        if not key and root:
            key = root[1].capitalize() + (" minor" if root[2] in ("m", "min", "minor") else " major")
        if not bpm or not meter or not key or bpm > 400 or meter > 32:
            raise ValueError("Supply BPM, meter and key or include Q:, M: and K: in the ABC score")
    return abc, bpm or None, meter or None, key or None


def captioned(item, ids, frames, tokenizer):
    import yaml

    genre, lyrics, lang = annotated(item)
    seconds = frames / 25
    prompt = contract.prepare_user_prompt(genre, lyrics)
    if len(f"# Caption\n{genre}\n\n# Lyric\n{lyrics or '[Instrumental]'}\n") > 4096:
        raise ValueError("Shorten the style or lyrics to fit ACE's 4096-character input")
    abc, bpm, meter, key = score_fields(item)
    chat = contract.build_chat_prompt(prompt + "\n\n# Reference\nnone\nuse_abc: " + ("true" if abc else "false"))
    meta = dict(bpm=bpm, caption=genre, duration=round(seconds), keyscale=key, language=lang, timesignature=meter)
    plan = {k: v for k, v in meta.items() if v is not None}
    text = (
        "<think>\n"
        + yaml.safe_dump(plan, allow_unicode=True, sort_keys=False, width=1000 if abc else 4096).strip()
        + "\n</think>"
    )
    score = "\n<abc>\n" + abc + "\n</abc>" if abc else ""
    prefix = data.check_ids(
        tokenizer.encode(chat + text + score + "\n\n", add_special_tokens=False), data.FIRST - 1, "prefix"
    )
    if len(prefix) + len(ids) > data.LIMIT:
        raise ValueError("Recording exceeds ACE context")
    cond = dict(
        caption=genre,
        lyrics=lyrics,
        duration_seconds=seconds,
        bpm=bpm,
        timesignature=str(meter) if meter else None,
        keyscale=key,
        vocal_language=lang,
        caption_source="user_input",
    )
    return dict(
        caption=genre,
        lyrics=lyrics,
        prefix=prefix,
        plan=text,
        condition=cond,
        abc=abc,
        depth=2,
        codes=ids,
        target=[data.FIRST + i for i in ids],
        family=item.get("song") or None,
    )


def _load(folder, key):
    """Load only pinned, already verified modules under private names, without running package initializers."""
    package = "_amf_recording_v1"
    if package not in sys.modules:
        mod = types.ModuleType(package)
        mod.__path__ = []
        sys.modules[package] = mod
    name = f"{package}.{key}"
    if name in sys.modules:
        return sys.modules[name]
    path = folder / (key + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module


def _encoder(folder, device, acoustic):
    if acoustic:
        cls = _load(folder, "ace_spec_encoder_v2").AceSpecEncoderV2
        return cls.from_pretrained(folder / "ace_spec_encoder_v2.safetensors", device=device)
    for key in ("audio", "encoder", "quantizer"):
        module = _load(folder / "wannabe_tokenizer", key)
    return module.WannabeTokenizer(str(folder / "flash-audiotok-v1.safetensors"), device=device)


def release():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def prepare(
    home, models, task, recordings, rights, fraction, seed, device, *, check=lambda: None, progress=lambda *a: None
):
    import soundfile as sf
    import torch
    from transformers import AutoTokenizer

    if task not in ("music", "dit") or not recordings or not isinstance(rights, str) or not rights.strip():
        raise ValueError("Select Music or DiT and record source and training permissions")
    models = Path(models)
    assets = models / "recording_encoder"
    for item in recordings:
        annotated(item)
        score_fields(item)
    check()
    missing = recording_assets.missing(models, task)
    if missing:
        raise ValueError(f"请先安装或校验个人研究用录音编码器。缺少或损坏的文件在 {assets} 下，首项为 {missing[0]}")
    identifier = uuid.uuid4().hex
    folder = data.child(Path(home) / "datasets", identifier)
    folder.mkdir(parents=True)
    enc = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(models / "lm", local_files_only=True, extra_special_tokens={})
        rows = []
        total = len(recordings)
        enc = _encoder(assets, device, False)
        for i, item in enumerate(recordings):
            progress("music", i, total)
            check()
            x, count = audio48(item)
            key = data.digest(x.numpy().tobytes())[:32]
            frames = x.shape[-1] // 1920
            with torch.inference_mode():
                raw, gain = enc.tokenize(x, batch_windows=1, return_gain=True)
            ids = data.check_ids(np.asarray(raw).reshape(-1).tolist(), data.LAST - data.FIRST, "recording codes")
            if len(ids) != frames:
                raise ValueError(f"Recording encoder frame mismatch ({len(ids)} vs {frames})")
            rec = captioned(item, ids, frames, tokenizer)
            rec.update(id=key, encoder="recording_v1", frames=frames, samples=count, gain_db=float(gain))
            rows.append(rec)
            sf.write(folder / (key + ".flac"), x[:, :count].T.numpy(), 48000, subtype="PCM_24")
            del x
        enc = tokenizer = None
        release()
        kept = data.split(rows, fraction, seed)
        for path in folder.glob("*.flac"):
            if path.stem not in {row["id"] for row in kept}:
                path.unlink()
        if task == "dit":
            check()
            enc = _encoder(assets, device, True)
            for i, row in enumerate(kept):
                progress("dit", i, len(kept))
                check()
                x, _ = audio48(dict(path=folder / (row["id"] + ".flac")))
                with torch.inference_mode():
                    z = enc.encode_track(x, device=device).float().cpu().numpy()
                if z.shape != (row["frames"], 128) or not np.isfinite(z).all():
                    raise ValueError("Invalid or misaligned recording latents")
                file = folder / (row["id"] + ".npy")
                np.save(file, z, allow_pickle=False)
                row["latent_sha256"] = data.digest(file.read_bytes())
                del x, z
        check()
        summary = dict(
            dataset=identifier,
            model=data.MODEL,
            task=task,
            depth=2,
            seed=seed,
            train=sum(r["split"] == "train" for r in kept),
            validation=sum(r["split"] == "validation" for r in kept),
            duplicates=len(rows) - len(kept),
            encoder="recording_v1",
            scored=sum(bool(r["abc"]) for r in kept),
            frames=sum(r["frames"] for r in kept),
        )
        data.json_write(folder / "manifest.json", dict(**summary, rows=kept, rights=rights.strip()))
        return summary
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    finally:
        enc = None
        release()
