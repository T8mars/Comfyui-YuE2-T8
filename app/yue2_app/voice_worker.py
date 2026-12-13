from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from .artifacts import write_artifact_manifest, verify_artifact_manifest
from .io import atomic_json, sha256, within
from .settings import model_directory
from .worker_common import JobContext, configure_environment


def _audio_path(root: Path, value: object, *, reference: bool = False) -> Path:
    candidate = Path(str(value or "")).expanduser().resolve()
    allowed = (root / "uploads",) if reference else (root / "uploads", root / "outputs" / "jobs")
    for base in allowed:
        try:
            resolved = within(base, candidate)
        except ValueError:
            continue
        if resolved.is_file() and not resolved.is_symlink():
            return resolved
    label = "参考音色" if reference else "待转换歌曲"
    raise ValueError(f"{label}文件不在允许的本地目录中：{candidate}")


def _number(request: dict, name: str, default: float, low: float, high: float) -> float:
    raw = request.get(name, default)
    if isinstance(raw, bool):
        raise ValueError(f"{name} 必须是数字")
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} 必须是数字") from exc
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} 必须在 {low} 到 {high} 之间")
    if name in {'diffusion_steps', 'semi_tone_shift', 'speaker_id'} and not value.is_integer():
        raise ValueError(f"{name} 必须是整数")
    return value


def _read_audio(path: Path) -> tuple[np.ndarray, int]:
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if audio.size == 0 or sample_rate <= 0 or not np.isfinite(audio).all():
        raise ValueError(f"音频无效：{path.name}")
    return audio, int(sample_rate)


def _resample(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate:
        return audio.astype(np.float32, copy=False)
    from scipy.signal import resample_poly
    divisor = math.gcd(source_rate, target_rate)
    return resample_poly(audio, target_rate // divisor, source_rate // divisor, axis=0).astype(np.float32)


def remix_audio(converted_vocal: Path, accompaniment: Path, destination: Path, *,
                vocal_gain_db: float = 0.0, accompaniment_gain_db: float = 0.0,
                sample_rate: int = 48000) -> dict:
    vocal, vocal_rate = _read_audio(converted_vocal)
    backing, backing_rate = _read_audio(accompaniment)
    vocal = _resample(vocal.mean(axis=1, keepdims=True), vocal_rate, sample_rate)
    backing = _resample(backing, backing_rate, sample_rate)
    if backing.shape[1] == 1:
        backing = np.repeat(backing, 2, axis=1)
    elif backing.shape[1] > 2:
        backing = backing[:, :2]
    vocal = np.repeat(vocal, 2, axis=1)
    frames = max(len(vocal), len(backing))
    mixed = np.zeros((frames, 2), dtype=np.float32)
    mixed[:len(vocal)] += vocal * (10.0 ** (vocal_gain_db / 20.0))
    mixed[:len(backing)] += backing * (10.0 ** (accompaniment_gain_db / 20.0))
    peak_before = float(np.max(np.abs(mixed))) if mixed.size else 0.0
    limiter_gain = min(1.0, 0.98 / peak_before) if peak_before > 0 else 1.0
    mixed *= limiter_gain
    if not np.isfinite(mixed).all() or float(np.max(np.abs(mixed))) <= 1e-7:
        raise RuntimeError("混音结果为空或包含无效采样")
    destination.parent.mkdir(parents=True, exist_ok=True)
    sf.write(destination, mixed, sample_rate, format="FLAC", subtype="PCM_24")
    return {
        "sample_rate": sample_rate,
        "channels": 2,
        "duration_seconds": round(frames / sample_rate, 3),
        "peak_before_limit": round(peak_before, 6),
        "limiter_gain": round(limiter_gain, 6),
    }


def gate_converted_vocal(reference_vocal: Path, converted_vocal: Path, destination: Path | None = None,
                         *, frame_ms: float = 20.0, padding_ms: float = 120.0) -> dict:
    """Mute RVC output where the separated source contains no usable vocal activity.

    Source separation can leave a very quiet, high-frequency residue in instrumental
    passages.  RVC may turn that residue into a stable pitched tone.  The gate follows
    the separated vocal's RMS envelope rather than the converted signal, so generated
    tones cannot hold the gate open.
    """
    reference, reference_rate = _read_audio(reference_vocal)
    converted, converted_rate = _read_audio(converted_vocal)
    mono = reference.mean(axis=1, dtype=np.float64)
    frame_samples = max(1, int(round(reference_rate * frame_ms / 1000.0)))
    frame_count = max(1, math.ceil(len(mono) / frame_samples))
    padded = np.pad(mono, (0, frame_count * frame_samples - len(mono)))
    frame_rms = np.sqrt(np.mean(np.square(padded.reshape(frame_count, frame_samples)), axis=1))
    noise_floor = float(np.quantile(frame_rms, 0.20))
    active_level = float(np.quantile(frame_rms, 0.90))
    threshold = max(1e-5, active_level * 0.01, min(noise_floor * 6.0, active_level * 0.15))
    confirmation_threshold = max(threshold * 2.0, active_level * 0.08)
    low_activity = frame_rms > threshold
    confirmed_activity = frame_rms > confirmation_threshold
    active = np.zeros_like(low_activity)
    discarded_segments = 0
    index = 0
    while index < frame_count:
        if not low_activity[index]:
            index += 1
            continue
        end = index + 1
        while end < frame_count and low_activity[end]:
            end += 1
        if confirmed_activity[index:end].any():
            active[index:end] = True
        else:
            discarded_segments += 1
        index = end
    padding_frames = max(0, int(round(padding_ms / frame_ms)))
    if padding_frames and active.any():
        kernel = np.ones(padding_frames * 2 + 1, dtype=np.int16)
        expanded = np.convolve(active.astype(np.int16), kernel, mode="full")
        active = expanded[padding_frames:padding_frames + frame_count] > 0

    # Use real time rather than sample indexes because Demucs and RVC commonly use
    # different sample rates. Linear interpolation makes the gate transitions quiet.
    frame_times = (np.arange(frame_count, dtype=np.float64) + 0.5) * frame_samples / reference_rate
    sample_times = np.arange(len(converted), dtype=np.float64) / converted_rate
    gain = np.interp(sample_times, frame_times, active.astype(np.float32), left=0.0, right=0.0)
    gated = converted * gain[:, None]
    destination = destination or converted_vocal
    destination.parent.mkdir(parents=True, exist_ok=True)
    sf.write(destination, gated, converted_rate, subtype="FLOAT")
    return {
        "version": "rms-v2",
        "threshold_rms": round(threshold, 8),
        "confirmation_threshold_rms": round(confirmation_threshold, 8),
        "noise_floor_rms": round(noise_floor, 8),
        "active_level_rms": round(active_level, 8),
        "active_fraction": round(float(np.mean(active)), 6),
        "muted_fraction": round(float(1.0 - np.mean(gain)), 6),
        "frame_ms": frame_ms,
        "padding_ms": padding_ms,
        "discarded_unconfirmed_segments": discarded_segments,
    }


def _run_seed_vc(root: Path, source: Path, reference: Path, output: Path, request: dict,
                 ctx: JobContext | None = None) -> Path:
    source_root = root / "vendor" / "seed-vc"
    model_root = model_directory(root, strict=True) / "Seed-VC"
    os.environ["SEED_VC_MODEL_ROOT"] = str(model_root)
    sys.path.insert(0, str(source_root))
    previous = Path.cwd()
    try:
        os.chdir(source_root)
        import inference

        args = SimpleNamespace(
            source=str(source),
            target=str(reference),
            output=str(output),
            diffusion_steps=int(request["diffusion_steps"]),
            length_adjust=1.0,
            inference_cfg_rate=float(request["cfg_rate"]),
            f0_condition=True,
            auto_f0_adjust=bool(request["auto_f0_adjust"]),
            semi_tone_shift=int(request["semi_tone_shift"]),
            checkpoint=str(model_root / "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth"),
            config=str(model_root / "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml"),
            fp16=True,
            progress_callback=(lambda completed, total: ctx.progress("converting_voice", completed, total)) if ctx else None,
            cancelled=ctx.cancelled if ctx else None,
        )
        inference.main(args)
    finally:
        os.chdir(previous)
    candidates = sorted(output.glob("vc_*.wav"), key=lambda path: path.stat().st_mtime)
    if len(candidates) != 1:
        raise RuntimeError(f"Seed-VC 未产生唯一的转换音轨（找到 {len(candidates)} 个）")
    return candidates[0]


def restore_voice_stage(previous: Path, output: Path, stage: str, files: list[str],
                        models: dict, source: dict) -> bool:
    if not (previous / (stage + "_manifest.json")).is_file():
        return False
    manifest = verify_artifact_manifest(previous, stage + "_manifest.json",
                                        "yue2-voice-" + stage + "-v1", set(files))
    if manifest["models"] != models or manifest.get("source") != source:
        return False
    for name in files:
        if previous.resolve() != output.resolve():
            shutil.copy2(previous / name, output / name)
    return True


def _run_rvc(root: Path, source: Path, output: Path, request: dict, voice: dict, ctx: JobContext) -> Path:
    from .rvc_training import run_stage
    directory = Path(voice['directory'])
    sid = str(request['speaker_id'])
    if sid not in voice['indices']:
        raise ValueError('所选说话人缺少匹配的音色 index')
    output.mkdir(parents=True, exist_ok=True)
    converted = output / 'rvc.wav'
    run_stage(root, model_directory(root, strict=True) / 'RVC', output / 'workspace', 'infer',
              ['--model', directory / 'model.pth', '--input', source, '--output', converted,
               '--index', within(directory, directory / voice['indices'][sid]), '--speaker-id', sid,
               '--pitch', request['semi_tone_shift'], '--index-rate', request['index_rate'],
               '--protect', request['protect'], '--f0-method', 'rmvpe', '--overwrite'], ctx)
    _read_audio(converted)
    return converted


def _separate_vocals(root: Path, source: Path, ctx: JobContext,
                     vocals_path: Path, accompaniment_path: Path) -> None:
    import torch
    import yaml
    from demucs.api import Separator
    from demucs.apply import BagOfModels
    from demucs.hf import load_safetensors_model

    model_root = model_directory(root, strict=True) / "Demucs"
    bag_config = yaml.safe_load((model_root / "htdemucs.yaml").read_text(encoding="utf-8"))
    model = load_safetensors_model(model_root / "955717e8.safetensors")
    bag = BagOfModels([model], bag_config.get("weights"), bag_config.get("segment"))
    separator = Separator.__new__(Separator)
    separator._model = bag
    separator._audio_channels = bag.audio_channels
    separator._samplerate = bag.samplerate

    def progress(value: dict) -> None:
        ctx.check_cancelled()
        length = max(1, int(value.get("audio_length") or 1))
        offset = max(0, int(value.get("segment_offset") or 0))
        ctx.update("separating_vocals", progress=min(0.99, offset / length))

    separator.update_parameter(
        device="cuda", shifts=1, overlap=0.25, split=True, segment=None,
        jobs=0, progress=False, callback=progress, callback_arg=None,
    )
    origin, stems = separator.separate_audio_file(source)
    vocal = stems["vocals"].detach().float().cpu()
    accompaniment = (origin - stems["vocals"]).detach().float().cpu()
    sf.write(vocals_path, vocal.numpy().T, bag.samplerate, subtype="FLOAT")
    sf.write(accompaniment_path, accompaniment.numpy().T, bag.samplerate, subtype="FLOAT")
    del stems, origin, separator, bag, model
    torch.cuda.empty_cache()


def compare_voices(root: Path, ctx: JobContext, raw: dict) -> dict:
    """Sequential child workers release all backend models between A/B runs."""
    from .workflow_worker import run_stage
    result = {'backend': 'compare', 'comparison': True, 'candidates': [],
              'completed_candidates': 0, 'requested_candidates': 2, 'partial': True, 'failures': []}
    for index, backend in enumerate(('seed-vc', 'rvc'), 1):
        request = {**raw, 'backend': backend}
        name = 'ab-' + backend
        if raw.get('resume_from'):
            previous = within(root / 'outputs/jobs', Path(raw['resume_from']))
            request['resume_from'] = str(previous / 'artifacts/stages' / name)
        ctx.update('starting', comparison_backend=backend, candidate=index, candidates=2, result=result)
        try:
            candidate = run_stage(root, ctx, name, 'voice_convert', request)
            result['candidates'].append(candidate)
            result['completed_candidates'] = len(result['candidates'])
            result['partial'] = len(result['candidates']) < 2
            ctx.update('remixing', result=result, resumable=True)
            atomic_json(ctx.job_dir / 'artifacts/comparison_result.json', result)
        except BaseException as exc:
            result['failures'].append({'backend': backend, 'error': str(exc)})
            ctx.update('converting_voice', result=result, resumable=bool(result['candidates']))
            atomic_json(ctx.job_dir / 'artifacts/comparison_result.json', result)
            if not isinstance(exc, Exception) or isinstance(exc, InterruptedError):
                raise
    if result['failures']:
        raise RuntimeError('；'.join(f"{item['backend']}: {item['error']}" for item in result['failures']))
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--job-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    job_dir = within(root / "outputs" / "jobs", args.job_dir)
    configure_environment(root)
    ctx = JobContext(job_dir)
    job = json.loads((job_dir / "job.json").read_text(encoding="utf-8-sig"))
    raw = job.get("request", {})
    try:
        if raw.get('backend') == 'compare':
            ctx.finish(result=compare_voices(root, ctx, raw))
            return 0
        request = {
            "backend": str(raw.get("backend", "seed-vc")),
            "source_path": raw.get("source_path"),
            "reference_path": raw.get("reference_path"),
            "diffusion_steps": int(_number(raw, "diffusion_steps", 30, 4, 50)),
            "cfg_rate": _number(raw, "cfg_rate", 0.7, 0.0, 1.5),
            "auto_f0_adjust": raw.get("auto_f0_adjust", False),
            "semi_tone_shift": int(_number(raw, "semi_tone_shift", 0, -12, 12)),
            "vocal_gain_db": _number(raw, "vocal_gain_db", 0, -18, 12),
            "accompaniment_gain_db": _number(raw, "accompaniment_gain_db", 0, -18, 12),
        }
        source = _audio_path(root, request["source_path"])
        voice = None
        reference = None
        if request['backend'] == 'rvc':
            from .rvc_library import verify_voice
            from .rvc_pitch import rvc_pitch_shift
            request['semi_tone_shift'] = rvc_pitch_shift(raw)
            request.update(voice_id=str(raw.get('voice_id', '')),
                           speaker_id=int(_number(raw, 'speaker_id', 0, 0, 109)),
                           index_rate=_number(raw, 'index_rate', .75, 0, 1),
                           protect=_number(raw, 'protect', .33, 0, .5))
            voice = verify_voice(root, request['voice_id'])
            if not voice.get('f0', True) and request['semi_tone_shift']:
                raise ValueError('所选 RVC 模型未启用音高条件，不支持指定移调')
            if str(request['speaker_id']) not in voice['indices']:
                raise ValueError('所选音色没有该说话人的模型索引')
            reference_info = {'voice_id': voice['id'], 'name': voice['name'], 'files': voice['files']}
        elif request['backend'] == 'seed-vc':
            reference = _audio_path(root, request["reference_path"], reference=True)
            reference_audio, reference_rate = _read_audio(reference)
            reference_seconds = len(reference_audio) / reference_rate
            if not 1.0 <= reference_seconds <= 30.0:
                raise ValueError("参考音色需要 1–30 秒的清晰干声，推荐 5–25 秒")
            reference_info = {'file': reference.name, 'sha256': sha256(reference),
                              'bytes': reference.stat().st_size, 'duration_seconds': round(reference_seconds, 3)}
        else:
            raise ValueError('不支持的音色转换方式')

        import torch
        # In ROCm PyTorch torch.backends.cudnn *is* the MIOpen backend, and MIOpen
        # JIT-compiles several fp32 kernels (spatial batchnorm, the GRU inside
        # RMVPE) through HIPRTC on first use. Wheels built without libc++ headers for
        # comgr fail that compile with
        #   fatal error: 'type_traits' file not found -> miopenStatusUnknownError
        # Disabling the backend makes conv/BN/RNN use PyTorch's native kernels,
        # which need no JIT. CUDA builds keep cuDNN enabled, and generation
        # (core_worker) is untouched -- it keeps using MIOpen for its GEMMs.
        if getattr(torch.version, "hip", None) is not None:
            torch.backends.cudnn.enabled = False
        if not torch.cuda.is_available():
            raise RuntimeError("参考音色运行时未检测到 CUDA/HIP 兼容 GPU")
        ctx.update("separating_vocals", pid=os.getpid(), gpu=torch.cuda.get_device_name(0))
        ctx.memory("voice_start")
        ctx.check_cancelled()
        output = job_dir / "artifacts" / "reference_cover"
        converted = output / "converted"
        output.mkdir(parents=True, exist_ok=True)
        separated_vocal = output / "separated_vocal.wav"
        backing_path = output / "accompaniment.wav"
        voice_manifest = json.loads(
            (model_directory(root, strict=True) / "VOICE_MODEL_MANIFEST.json").read_text(encoding="utf-8-sig"))
        if voice:
            voice_manifest = {'schema': 1, 'components': {'Demucs': voice_manifest['components']['Demucs']}}
        previous = output
        if raw.get("resume_from"):
            previous = within(root / "outputs" / "jobs", Path(raw["resume_from"])) / "artifacts" / "reference_cover"
        from . import voice_cache
        separation_models, separation_source = voice_cache.identity(voice_manifest, sha256(source))
        separation_files = ["separated_vocal.wav", "accompaniment.wav"]
        if restore_voice_stage(previous, output, "separation", separation_files, separation_models, separation_source):
            ctx.update("separating_vocals", resumed_stage="separation")
        elif voice_cache.restore(root, output, separation_models, separation_source, ctx):
            ctx.update("separating_vocals", separation_cache_hit=True)
        else:
            _separate_vocals(root, source, ctx, separated_vocal, backing_path)
            voice_cache.save(root, output, separation_models, separation_source, ctx)
            ctx.update("separating_vocals", separation_cache_hit=False)
        write_artifact_manifest(output, "separation_manifest.json", "yue2-voice-separation-v1",
                                separation_files, models=separation_models, source=separation_source)
        ctx.update("separating_vocals", resumable=True)
        ctx.memory("separation_saved")

        ctx.update("loading_voice_model")
        ctx.check_cancelled()
        ctx.update("converting_voice", diffusion_steps=request["diffusion_steps"])
        converted_vocal = output / "converted_vocal.wav"
        conversion_source = {**separation_source, "reference_sha256": sha256(reference) if reference else None,
                             "settings": {k: request[k] for k in (
                                 "diffusion_steps", "cfg_rate", "auto_f0_adjust", "semi_tone_shift")}}
        conversion_files = ["converted_vocal.wav"]
        activity_gate_info = None
        if voice:
            voice_manifest['components']['RVC'] = json.loads((root / 'app/yue2_app/rvc_assets.json').read_text(encoding='utf-8'))
            voice_manifest['components']['UserVoice'] = reference_info
            conversion_source.update(voice=reference_info, settings={key: request[key] for key in (
                'backend', 'voice_id', 'speaker_id', 'semi_tone_shift', 'index_rate', 'protect')})
            conversion_source['settings']['vocal_activity_gate'] = 'rms-v2'
            conversion_files.append("vocal_activity_gate.json")
        if not restore_voice_stage(previous, output, "conversion", conversion_files, voice_manifest, conversion_source):
            raw_converted = (_run_rvc(root, separated_vocal, converted, request, voice, ctx) if voice else
                             _run_seed_vc(root, separated_vocal, reference, converted, request, ctx))
            shutil.copy2(raw_converted, converted_vocal)
            if voice:
                activity_gate_info = gate_converted_vocal(separated_vocal, converted_vocal)
                atomic_json(output / "vocal_activity_gate.json", activity_gate_info)
        else:
            ctx.update("converting_voice", resumed_stage="conversion")
            if voice:
                activity_gate_info = json.loads(
                    (output / "vocal_activity_gate.json").read_text(encoding="utf-8-sig"))
        write_artifact_manifest(output, "conversion_manifest.json", "yue2-voice-conversion-v1",
                                conversion_files, models=voice_manifest, source=conversion_source)
        ctx.memory("conversion_saved")
        ctx.check_cancelled()

        ctx.update("remixing")
        final_audio = output / "audio.flac"
        audio_info = remix_audio(
            converted_vocal, backing_path, final_audio,
            vocal_gain_db=request["vocal_gain_db"],
            accompaniment_gain_db=request["accompaniment_gain_db"],
        )
        manifest_source = {
            "song": {"file": source.name, "sha256": sha256(source), "bytes": source.stat().st_size},
            "reference_voice": reference_info,
        }
        result_files = ["audio.flac", "converted_vocal.wav", "separated_vocal.wav", "accompaniment.wav"]
        if voice:
            result_files.append("vocal_activity_gate.json")
        manifest_path, _ = write_artifact_manifest(
            output, "reference_cover_manifest.json", "yue2-reference-cover-v1",
            result_files,
            models=voice_manifest, source=manifest_source, config={key: value for key, value in request.items()
                                                                  if not key.endswith("_path")},
        )
        result = {
            "backend": request['backend'],
            "voice_name": voice['name'] if voice else reference.name,
            "audio": str(final_audio),
            "converted_vocal": str(converted_vocal),
            "separated_vocal": str(separated_vocal),
            "accompaniment": str(backing_path),
            "artifact_dir": str(output),
            "manifest": str(manifest_path),
            "audio_info": audio_info,
            "vocal_activity_gate": activity_gate_info,
            "settings": {key: value for key, value in request.items() if not key.endswith("_path")},
        }
        atomic_json(output / "job_result.json", result)
        ctx.memory("voice_complete")
        ctx.finish(result=result)
        return 0
    except BaseException as exc:
        ctx.fail(exc)
        return 130 if isinstance(exc, (InterruptedError, KeyboardInterrupt)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
