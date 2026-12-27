from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import shutil
import tempfile
from pathlib import Path

import numpy as np

from .artifacts import (
    assert_provenance,
    generation_provenance,
    manifest_reference,
    verify_artifact_manifest,
    verify_hash_manifest,
    write_artifact_manifest,
)
from . import instrumental, yue2_models
from .config import model_paths, upstream_path
from .io import atomic_json, within
from .vae_decoders import STANDARD, resolve as resolve_vae_decoder
from .worker_common import JobContext, configure_environment


def add_upstream(root: Path) -> None:
    source = upstream_path(root)
    if not (source / "yue2").is_dir():
        raise FileNotFoundError(f"找不到随节点发布的 YuE2 推理源码：{source}")
    sys.path.insert(0, str(source))


VAE_CORE_FRAME_CHOICES = frozenset({128, 256, 512, 1024})


def vae_core_frames_for(request: dict, physical_memory_gib: float | None = None) -> int:
    """Choose a validated VAE tile from the smaller of device memory and the requested budget."""
    explicit = request.get("vae_core_frames")
    if explicit is not None:
        if type(explicit) is not int or explicit not in VAE_CORE_FRAME_CHOICES:
            choices = ", ".join(map(str, sorted(VAE_CORE_FRAME_CHOICES)))
            raise ValueError(f"vae_core_frames 必须是以下整数之一：{choices}")
        return explicit
    budget = float(request.get("memory_budget_gib", 23.5))
    if physical_memory_gib is None:
        try:
            import torch
            device = torch.cuda.current_device()
            physical_memory_gib = torch.cuda.get_device_properties(device).total_memory / 2**30
        except Exception:
            physical_memory_gib = budget
    effective_memory_gib = min(float(physical_memory_gib), budget)
    if effective_memory_gib <= 12 and request.get("vae_decoder") not in (None, STANDARD):
        # VAE-RS x3 reads 60 frames on each side of a tile, so a 128 core already decodes 248 frames.
        return 128
    if request.get("model_loading", "auto") == "cpu-offload" or (request.get("model_loading", "auto") == "auto" and effective_memory_gib <= 12):
        return 128
    return 1024 if effective_memory_gib >= 20 else 512


def loading_mode(request: dict, name: str, *, free_gib=None) -> str:
    """Choose a BF16 layout without reserving memory owned by other applications."""
    mode = request.get("model_loading", "auto")
    if mode != "auto" or request.get("backend") == "vllm":
        return mode
    if free_gib is None:
        try:
            import torch
            free_gib = torch.cuda.mem_get_info()[0] / 2**30
            if sys.platform == "win32":
                # A WDDM process may see a virtual budget larger than physical free VRAM.
                from .memory import query_gpu_memory
                cards = query_gpu_memory().get("gpus", [])
                if len(cards) == 1:
                    free_gib = min(free_gib, cards[0]["free_bytes"] / 2**30)
        except (ImportError, RuntimeError, AssertionError, AttributeError):
            return mode
    usable = min(float(request.get("memory_budget_gib", 23.5)) - 2, free_gib - 0.75)
    depth = yue2_models.DEPTH[name]
    abc = request.get("abc_sampling") or {}
    music = request.get("semantic_sampling") or {}
    tokens = int(music.get("max_tokens", 9000))
    prompt = sum(len(str(request.get(key, "")).encode()) for key in ("style", "lyrics", "abc")) + 128
    if request.get("cot", "full") != "off" and not request.get("abc"):
        prompt += int(abc.get("max_tokens", 4096))
    streams = 2 if request.get("cfg_scale", 1.01 if request.get("cot") == "off" else 1) != 1 else 1
    cache = min(24576, prompt + tokens) * streams * depth * 2 * 8 * 128 * 2 / 2**30
    weights = yue2_models.pin(name)["size"] / 2**30
    if usable >= weights + cache + 1.25:
        return "gpu"
    if usable >= weights * 0.5 + 1.05 + cache:
        return "staged"
    return "cpu-offload"


def plan_identity(weights: dict) -> dict:
    name = yue2_models.selected(weights)
    return {"yue2_model": name, "sha256": yue2_models.pin(name)["sha256"],
            "vae_sha256": yue2_models.pin(yue2_models.VAE)["sha256"]}


def check_plan(plan, weights: dict) -> None:
    recorded = plan.backbone
    if (not recorded and yue2_models.selected(weights) == yue2_models.DEFAULT):
        return  # Older plans predate model selection.
    if recorded != plan_identity(weights):
        raise ValueError("乐谱计划的底模与当前选择不一致。请切回原底模，或用 ABC 新建生成任务。")


def create_pipe(root: Path, request: dict):
    from yue2 import YuE2Pipeline

    name = yue2_models.selected(request)
    paths = model_paths(root, yue2_model=name)
    mode = loading_mode(request, name)
    backend = request.get("backend", "torch-eager")
    budget = float(request.get("memory_budget_gib", 23.5))
    pipe = YuE2Pipeline.from_pretrained(
        str(paths["model"]), vae=str(paths["vae"]), device="cuda",
        memory_budget_gib=budget, backend=backend, quantization="none",
        model_loading=request.get("model_loading", "auto"), resolved_loading=mode,
        offload_ar=bool(request.get("offload_ar", True)), local_files_only=True,
        nar_attention=request.get("nar_attention", "sdpa"),
        nar_query_chunk_size=int(request.get("nar_query_chunk_size", 256)),
        verify_hashes=bool(request.get("verify_hashes", False)), progress=False,
        vae_core_frames=vae_core_frames_for(request, 10 if mode in ("staged", "cpu-offload") else None),
        vae_decoder=resolve_vae_decoder(root, request.get("vae_decoder")),
    )
    if name != yue2_models.DEFAULT:
        pipe.weights["yue2_model"] = name
    if isinstance(pipe.weights, dict):
        # A bad model must fail before even the planning stage.
        generation_provenance(root, pipe.weights)
    model_asset_id = str(request.get("style_model_asset_id", "")).strip()
    if model_asset_id:
        if backend == "vllm":
            raise ValueError("歌曲风格模型当前只支持 PyTorch 后端")
        from .asset_library import AssetLibrary
        from .training_resources import resource_directory
        from .yue2_adapter import inspect_adapter, file_sha256, merge_ar_adapter, merge_nar_companion
        library = AssetLibrary(root)
        asset = library.get_asset(model_asset_id)
        if asset.get("kind") != "model" or asset.get("metadata", {}).get("model_type") != "yue2_ar_lora":
            raise ValueError("所选资产不是 YuE2 歌曲风格模型")
        yue2_models.check_adapter(name, asset.get("metadata", {}))
        supported_cot = asset.get("metadata", {}).get("supported_cot", ["off"])
        if request.get("cot", "full") not in supported_cot:
            raise ValueError("这个歌曲风格模型首期只通过了“直接生成”模式，请将规划模式设为直接生成")
        adapter, _ = library.revision_file(model_asset_id)
        nar = resource_directory(root) / "nar_lora_joint_v4.pt"
        scale = float(request.get("style_model_scale", 1.0))
        expected_ar = inspect_adapter(adapter, scale=scale)
        yue2_models.check_adapter(name, expected_ar["metadata"])
        if (asset["metadata"].get("adapter_content_sha256") and
                asset["metadata"]["adapter_content_sha256"] != expected_ar["content_sha256"]):
            raise ValueError("歌曲风格模型与训练记录不一致")
        if name in yue2_models.STANDALONE and expected_ar["metadata"].get("base") != yue2_models.provenance(root, name, vae=False):
            raise ValueError(f"{name} 的 LoRA 缺少匹配的训练来源")
        # A zero-strength A/B control must not install the 3B acoustic
        # companion either. It replaces input/output layers even at AR scale 0.
        if scale == 0:
            return pipe
        if name == yue2_models.DEFAULT and not nar.is_file():
            raise ValueError("这个风格模型需要 v4 NAR 配套资源，请先在训练工作台安装")
        expected_nar = None if name in yue2_models.STANDALONE else {"sha256": file_sha256(nar), "bytes": nar.stat().st_size, "rank": 32,
                        "merged_linears": 196, "io_replaced": True,
                        "scaling_convention": "weight_plus_scale_times_B_matmul_A"}
        if expected_nar:
            from .training_resources import manifest as training_manifest
            if expected_nar["sha256"] != training_manifest()["files"][nar.name]["sha256"]:
                raise ValueError("3B 声学配套权重校验失败")
        def apply_adapter(model):
            ar_info = merge_ar_adapter(model, adapter, scale=scale)
            nar_info = merge_nar_companion(model, nar) if expected_nar else None
            if ar_info != expected_ar or nar_info != expected_nar:
                raise ValueError("歌曲风格模型运行时身份与加载前校验不一致")
            return model
        # Apply exactly once to the CPU model, before moving either tower.
        pipe.model_transform = apply_adapter
        # Provenance participates in request/checkpoint identity before lazy load.
        pipe.weights["style_adapter"] = expected_ar
        if expected_nar:
            pipe.weights["nar_companion"] = expected_nar
    return pipe


def instrumental_style(style: str) -> str:
    """Translate a UI intent into native text conditions, without a hard no-vocal guarantee."""
    # Remove common affirmative voice tags, including both shipped form defaults.
    voice = r"\b(?:(?:warm|female|male|lead|solo|soft|clear|tender|gentle|expressive|breathy|airy|childlike|young|powerful|emotive|intimate)\s+)*(?:vocals?|voice|singing|choir|singer|soprano|alto|tenor|baritone)\b"
    parts = []
    for part in re.split(r"[,;\n]", style):
        # An existing negative voice instruction already agrees with the intent.
        if not (re.search(r"\b(?:no|without)\s+(?:\w+\s+){0,2}(?:vocals?|voice|singing|choir)\b", part, re.I)
                or re.search(r"(?:无需?|不要|没有)(?:人声|演唱|歌声|合唱)", part)):
            part = re.sub(voice, "", part, flags=re.I)
            part = re.sub(r"(?:温暖|柔和|清晰|男|女|主唱|独唱)*(?:人声|演唱|歌声|合唱)", "", part)
        if part.strip():
            parts.append(part.strip())
    return "Instrumental music only; no singing, no vocals, no spoken voice, no choir. " + ", ".join(parts)


def generation_kwargs(request: dict, seed: int | None = None) -> dict:
    result = {
        "style": str(request.get("style", "")),
        "lyrics": str(request.get("lyrics", "")),
        "cot": request.get("cot", "full"),
        "seed": int(request.get("seed", 831001) if seed is None else seed),
    }
    if instrumental.requested(request.get("instrumental")):
        result["style"] = instrumental_style(result["style"])
        result["lyrics"] = "[instrumental]"
    if request.get("abc"):
        result["abc"] = str(request["abc"])
    if request.get("cfg_scale") is not None:
        result["cfg_scale"] = float(request["cfg_scale"])
    if request.get("abc_sampling"):
        result["abc_sampling"] = dict(request["abc_sampling"])
    if request.get("semantic_sampling"):
        result["semantic_sampling"] = dict(request["semantic_sampling"])
    return result


def generate_one(pipe, ctx: JobContext, request: dict, destination: Path, seed: int, initial_plan=None):
    from yue2.pipeline import SongResult
    from yue2.storage import identity
    root = getattr(ctx, "root", ctx.job_dir.parents[2])

    # Reject incompatible decoders before expensive AR work or resume writes.
    provenance = generation_provenance(root, pipe.weights)
    kwargs = generation_kwargs(request, seed)
    request_only = {k: v for k, v in kwargs.items() if k not in {"abc_sampling", "semantic_sampling"}}
    song_request = initial_plan.request if initial_plan is not None else pipe._request(**request_only)
    config = pipe.effective_config(song_request, kwargs.get("abc_sampling"), kwargs.get("semantic_sampling"))
    request_identity = identity({"request": song_request.to_dict(), "config": config, "weights": pipe.weights})
    started = time.perf_counter()
    pipe.on_stage_progress, pipe.on_memory = ctx.progress, ctx.memory
    ctx.memory("generation_start", device=str(pipe.device))
    checkpoint = destination / "checkpoints"
    resume = checkpoint
    if request.get("resume_from"):
        resume = within(root / "outputs" / "jobs", Path(request["resume_from"])) / "artifacts" / destination.name / "checkpoints"
    checkpoint_identity = identity({"request": song_request.to_dict(), "weights": pipe.weights,
                                    "generation": config["generation"]})
    if (resume / "identity.json").is_file():
        saved = json.loads((resume / "identity.json").read_text(encoding="utf-8"))
        if saved.get("identity") != checkpoint_identity:
            raise ValueError("恢复工件与当前歌词、乐谱、种子或模型配置不一致")
    elif resume != checkpoint:
        # Old failures without checkpoints are valid retries from the beginning.
        resume = checkpoint
    atomic_json(checkpoint / "identity.json", {"identity": checkpoint_identity})
    ctx.check_cancelled()
    ctx.update("planning", seed=seed, tokens=0)
    if (resume / "plan" / "plan_manifest.json").is_file():
        from yue2 import SymbolicPlan
        verify_hash_manifest(resume / "plan", "plan_manifest.json", {"plan.json", "prefix.npy", "abc_tokens.npy"})
        plan = SymbolicPlan.load(resume / "plan")
        check_plan(plan, pipe.weights)
        if plan.request.to_dict() != song_request.to_dict():
            raise ValueError("恢复计划与请求不一致")
    elif initial_plan is not None:
        plan = initial_plan
    else:
        plan = pipe.plan(request=song_request, abc_sampling=kwargs.get("abc_sampling"),
                         cancelled=ctx.cancelled, on_token=ctx.token)
        instrumental.prepare_plan(pipe, plan, request)
    plan.backbone = plan_identity(pipe.weights)
    if not (checkpoint / "plan" / "plan_manifest.json").is_file():
        atomic_stage(checkpoint / "plan", lambda temporary: plan.save(temporary))
    ctx.check_cancelled()
    semantic_start = time.perf_counter()
    ctx.update("semantic", seed=seed, tokens=0, abc_truncated=bool(plan.truncated),
               checkpoint=str(checkpoint), resumable=True)
    if (resume / "semantic" / "semantic_manifest.json").is_file():
        semantic, manifest, _ = load_semantic(resume / "semantic")
        assert_provenance(manifest, root, pipe.weights)
        if semantic.plan.request.to_dict() != song_request.to_dict():
            raise ValueError("恢复结构与请求不一致")
        ctx.update("semantic", resumed_stage="semantic")
    else:
        semantic = pipe.generate_semantic(plan, sampling=kwargs.get("semantic_sampling"),
                                          cancelled=ctx.cancelled, on_token=ctx.token)
    if not (checkpoint / "semantic" / "semantic_manifest.json").is_file():
        atomic_stage(checkpoint / "semantic", lambda temporary: save_semantic(
            temporary, semantic, models=provenance, semantic_sampling=kwargs.get("semantic_sampling")))
    ctx.memory("semantic_saved", frames=len(semantic.tokens))
    ctx.check_cancelled()
    nar_start = time.perf_counter()
    ctx.update("synthesis", seed=seed, semantic_truncated=bool(semantic.truncated))
    if (resume / "latent" / "latent_manifest.json").is_file():
        manifest = verify_artifact_manifest(resume / "latent", "latent_manifest.json",
                                             "yue2-latent-v1", {"latent.npy", "semantic_manifest.json"})
        saved_semantic, _, _ = load_semantic(resume / "latent")
        assert_provenance(manifest, root, pipe.weights)
        if saved_semantic.tokens != semantic.tokens or saved_semantic.plan.request.to_dict() != song_request.to_dict():
            raise ValueError("恢复声学工件与结构不一致")
        if manifest.get("config", {}).get("effective_generation", {}).get("generation") != config["generation"]:
            raise ValueError("恢复声学工件的生成参数不一致")
        latents = np.load(resume / "latent" / "latent.npy", allow_pickle=False)
        if latents.shape != (len(semantic.tokens), 64) or not np.isfinite(latents).all():
            raise ValueError("恢复声学工件的形状或数值无效")
        ctx.update("synthesis", resumed_stage="latent")
    else:
        latents = pipe.synthesize(semantic, cancelled=ctx.cancelled)
    if not (checkpoint / "latent" / "latent_manifest.json").is_file():
        def save_latent(temporary):
            save_semantic(temporary, semantic, models=provenance,
                          semantic_sampling=kwargs.get("semantic_sampling"))
            np.save(temporary / "latent.npy", np.asarray(latents, dtype=np.float32))
            write_artifact_manifest(temporary, "latent_manifest.json", "yue2-latent-v1",
                                    ["latent.npy", "semantic_manifest.json"], models=provenance,
                                    config={"effective_generation": config, "nar_stats": pipe.nar_stats})
        atomic_stage(checkpoint / "latent", save_latent)
    ctx.memory("latent_saved", frames=len(latents), nar_stats=pipe.nar_stats)
    nar_seconds = time.perf_counter() - nar_start
    ctx.check_cancelled()
    vae_start = time.perf_counter()
    ctx.update("decoding", seed=seed)
    audio = pipe.decode(latents)
    ctx.memory("decoded")
    ctx.check_cancelled()
    timing = {
        "abc": plan.timing,
        # Use wall time for this attempt, including checkpoint I/O, even on resume.
        "stages": {"model_loading": config.get("model_loading"),
                   "plan": semantic_start - started, "ar": nar_start - semantic_start,
                   "nar": nar_seconds, "vae": time.perf_counter() - vae_start},
        "semantic": semantic.timing,
        "nar_seconds": nar_seconds,
        "vae_seconds": time.perf_counter() - vae_start,
        "load": dict(pipe.load_timing),
        "e2e_seconds": time.perf_counter() - started,
        "nar_attention": dict(pipe.nar_stats),
        "resume_from": request.get("resume_from"),
    }
    result = SongResult(audio, 48000, semantic, latents, config, pipe.weights, timing, request_identity)
    receipt = result.save_artifacts(destination)
    ctx.check_cancelled()
    return receipt, result


def atomic_stage(destination: Path, writer) -> None:
    """Expose a checkpoint only after all its files and manifests are durable."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Keep staging on the same filesystem for atomic rename, but use a short
    # reserved name so nested reference-cover jobs do not hit Windows MAX_PATH.
    temporary = Path(tempfile.mkdtemp(prefix="s-", dir=destination.parent))
    try:
        writer(temporary)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def generation_result(completed: list[dict], requested: int, failures: list[dict] | None = None) -> dict:
    failures = failures or []
    first = completed[0]
    return {
        "candidates": completed,
        "yue2_model": first.get("yue2_model", yue2_models.DEFAULT),
        "audio": first["audio"],
        "artifact_dir": first["directory"],
        "truncated": first["truncated"],
        "requested_candidates": requested,
        "completed_candidates": len(completed),
        "failures": failures,
        "partial": bool(failures or len(completed) < requested),
    }


def run_generate(root: Path, ctx: JobContext, request: dict) -> dict:
    ctx.root = root
    artifacts = ctx.job_dir / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    count = max(1, min(8, int(request.get("candidates", 1))))
    base_seed = int(request.get("seed", 831001))
    seeds = request.get("seeds") or [base_seed + index for index in range(count)]
    if len(seeds) != count:
        raise ValueError("seeds 数量必须与 candidates 一致")
    pipe = create_pipe(root, request)
    pipe.on_stage_progress, pipe.on_memory = ctx.progress, ctx.memory
    completed = []
    failures = []
    try:
        for index, seed in enumerate(seeds):
            ctx.check_cancelled()
            destination = artifacts / ("song" if count == 1 else f"candidate-{index + 1:03d}")
            ctx.update("candidate", candidate=index + 1, candidates=count, seed=int(seed))
            try:
                receipt, result = generate_one(pipe, ctx, request, destination, int(seed))
                completed.append({
                    "index": index + 1,
                    "yue2_model": yue2_models.selected(request),
                    "seed": int(seed),
                    "directory": str(destination),
                    "audio": str(destination / "audio.flac"),
                    "abc": str(destination / "score.abc") if result.abc is not None else None,
                    "result": str(destination / "result.json"),
                    "truncated": result.truncated,
                    "identity": receipt["identity"],
                    "audio_seconds": receipt["audio_seconds"],
                    "stages": receipt.get("timing", {}).get("stages"),
                })
                ctx.update("candidate", candidate=index + 1, candidates=count, seed=int(seed),
                           result=generation_result(completed, count, failures))
            except BaseException as exc:
                failure = {"index": index + 1, "status": "failed", "type": type(exc).__name__,
                           "error": str(exc), "seed": int(seed)}
                atomic_json(destination / "failure.json", failure)
                if isinstance(exc, (InterruptedError, KeyboardInterrupt)) or not completed:
                    raise
                failures.append(failure)
                return generation_result(completed, count, failures)
    finally:
        pipe.close()
        ctx.memory("pipeline_closed")
    return generation_result(completed, count, failures)


def run_plan(root: Path, ctx: JobContext, request: dict) -> dict:
    destination = ctx.job_dir / "artifacts" / "plan"
    # Planning never allocates a semantic token cache.
    pipe = create_pipe(root, {**request, "semantic_sampling": {"max_tokens": 0}})
    pipe.on_stage_progress, pipe.on_memory = ctx.progress, ctx.memory
    try:
        kwargs = generation_kwargs(request)
        kwargs.pop("semantic_sampling", None)
        ctx.update("planning", tokens=0)
        plan = pipe.plan(**kwargs, cancelled=ctx.cancelled, on_token=ctx.token)
        instrumental.prepare_plan(pipe, plan, request)
        ctx.check_cancelled()
        plan.backbone = plan_identity(pipe.weights)
        plan.save(destination)
        return {"plan_dir": str(destination), "abc": plan.abc, "truncated": bool(plan.truncated),
                "request": plan.request.to_dict()}
    finally:
        pipe.close()
        ctx.memory("pipeline_closed")


def load_semantic(source: Path):
    from yue2 import SymbolicPlan
    from yue2.pipeline import SemanticResult

    manifest_path = source / "semantic_manifest.json"
    manifest = verify_artifact_manifest(
        source, manifest_path.name, "yue2-semantic-v1",
        {"semantic.npy", "semantic.json", "plan_manifest.json"},
    )
    verify_hash_manifest(
        source, "plan_manifest.json", {"plan.json", "abc_tokens.npy", "prefix.npy"},
    )
    plan = SymbolicPlan.load(source)
    info = json.loads((source / "semantic.json").read_text(encoding="utf-8"))
    array = np.load(source / "semantic.npy", allow_pickle=False)
    if array.ndim != 1 or array.dtype.kind not in "iu":
        raise ValueError("无效的 semantic.npy")
    semantic = SemanticResult(plan, [int(value) for value in array], info.get("timing", {}),
                              bool(info.get("truncated")))
    return semantic, manifest, manifest_path


def save_semantic(destination: Path, semantic, *, models: dict,
                  semantic_sampling: dict | None = None,
                  source: dict | None = None) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    semantic.plan.save(destination)
    np.save(destination / "semantic.npy", np.asarray(semantic.tokens, dtype=np.int32))
    atomic_json(destination / "semantic.json", {
        "timing": semantic.timing,
        "truncated": semantic.truncated,
        "semantic_sampling": semantic_sampling,
    })
    path, _ = write_artifact_manifest(
        destination, "semantic_manifest.json", "yue2-semantic-v1",
        ["semantic.npy", "semantic.json", "plan_manifest.json"],
        models=models, source=source,
        config={"semantic_sampling": semantic_sampling},
    )
    return path


def run_semantic(root: Path, ctx: JobContext, request: dict) -> dict:
    from yue2 import SymbolicPlan

    plan_path = within(root / "outputs" / "jobs", Path(request["plan_dir"]))
    verify_hash_manifest(
        plan_path, "plan_manifest.json", {"plan.json", "abc_tokens.npy", "prefix.npy"},
    )
    plan = SymbolicPlan.load(plan_path)
    destination = ctx.job_dir / "artifacts" / "semantic"
    pipe = create_pipe(root, request)
    pipe.on_stage_progress, pipe.on_memory = ctx.progress, ctx.memory
    try:
        provenance = generation_provenance(root, pipe.weights)
        check_plan(plan, pipe.weights)
        ctx.update("semantic", tokens=0)
        semantic = pipe.generate_semantic(plan, sampling=request.get("semantic_sampling"),
                                          cancelled=ctx.cancelled, on_token=ctx.token)
        ctx.check_cancelled()
        manifest = save_semantic(
            destination, semantic,
            models=provenance,
            semantic_sampling=request.get("semantic_sampling"),
            source={"plan_manifest": manifest_reference(plan_path / "plan_manifest.json")},
        )
        return {"semantic_dir": str(destination), "truncated": bool(semantic.truncated),
                "tokens": len(semantic.tokens), "manifest": str(manifest)}
    finally:
        pipe.close()
        ctx.memory("pipeline_closed")


def run_synthesize(root: Path, ctx: JobContext, request: dict) -> dict:
    source = within(root / "outputs" / "jobs", Path(request["semantic_dir"]))
    semantic, semantic_manifest, semantic_manifest_path = load_semantic(source)
    destination = ctx.job_dir / "artifacts" / "synthesis"
    destination.mkdir(parents=True, exist_ok=True)
    pipe = create_pipe(root, request)
    pipe.on_stage_progress, pipe.on_memory = ctx.progress, ctx.memory
    try:
        assert_provenance(semantic_manifest, root, pipe.weights)
        ctx.update("synthesis")
        latents = pipe.synthesize(semantic, cancelled=ctx.cancelled)
        ctx.check_cancelled()
        np.save(destination / "latent.npy", np.asarray(latents, dtype=np.float32))
        provenance = generation_provenance(root, pipe.weights)
        local_semantic_manifest = save_semantic(
            destination, semantic, models=provenance,
            semantic_sampling=semantic_manifest.get("config", {}).get("semantic_sampling"),
            source={"input_semantic_manifest": manifest_reference(semantic_manifest_path)},
        )
        latent_manifest, _ = write_artifact_manifest(
            destination, "latent_manifest.json", "yue2-latent-v1",
            ["latent.npy", "semantic_manifest.json"], models=provenance,
            source={"semantic_manifest": manifest_reference(local_semantic_manifest)},
            config={"effective_generation": pipe.effective_config(
                semantic.plan.request, None,
                semantic_manifest.get("config", {}).get("semantic_sampling"),
            )},
        )
        return {"latent_dir": str(destination), "latent": str(destination / "latent.npy"),
                "frames": int(latents.shape[0]), "manifest": str(latent_manifest)}
    finally:
        pipe.close()
        ctx.memory("pipeline_closed")


def decoder_record(pipe) -> dict:
    """The selected YuE2-VAE-RS release for decode manifests; nothing for the pinned YuE2-Vae decoder."""
    decoder = getattr(pipe, "vae_decoder", None)
    if not isinstance(decoder, dict):
        return {}
    return {"vae_decoder": {key: decoder[key] for key in ("release", "file", "bytes", "sha256", "source", "revision")},
            "vae_halo_frames": decoder["halo_frames"]}


def run_decode(root: Path, ctx: JobContext, request: dict) -> dict:
    import soundfile as sf

    source = within(root / "outputs" / "jobs",
                    Path(request.get("latent") or Path(request["latent_dir"]) / "latent.npy"))
    canonical_source = within(root / "outputs" / "jobs", source.parent / "latent.npy")
    if source != canonical_source:
        raise ValueError("解码只接受 latent_manifest.json 记录的 latent.npy")
    latent_manifest_path = source.parent / "latent_manifest.json"
    latent_manifest = verify_artifact_manifest(
        source.parent, latent_manifest_path.name, "yue2-latent-v1",
        {"latent.npy", "semantic_manifest.json"},
    )
    verify_artifact_manifest(
        source.parent, "semantic_manifest.json", "yue2-semantic-v1",
        {"semantic.npy", "semantic.json", "plan_manifest.json"},
    )
    verify_hash_manifest(
        source.parent, "plan_manifest.json", {"plan.json", "abc_tokens.npy", "prefix.npy"},
    )
    latents = np.load(canonical_source, allow_pickle=False)
    destination = ctx.job_dir / "artifacts" / "decode"
    destination.mkdir(parents=True, exist_ok=True)
    pipe = create_pipe(root, request)
    pipe.on_stage_progress, pipe.on_memory = ctx.progress, ctx.memory
    try:
        assert_provenance(latent_manifest, root, pipe.weights)
        ctx.update("decoding")
        audio = pipe.decode(latents)
        ctx.check_cancelled()
        path = destination / "audio.flac"
        sf.write(path, audio, 48000, subtype="PCM_24")
        ctx.check_cancelled()
        decode_manifest, _ = write_artifact_manifest(
            destination, "decode_manifest.json", "yue2-decode-v1",
            ["audio.flac"], models=generation_provenance(root, pipe.weights),
            source={"latent_manifest": manifest_reference(latent_manifest_path)},
            config={"sample_rate": 48000, "vae_decode": "halo_crop",
                    **decoder_record(pipe)},
        )
        return {"audio": str(path), "artifact_dir": str(destination),
                "sample_rate": 48000, "audio_seconds": len(audio) / 48000,
                "manifest": str(decode_manifest)}
    finally:
        pipe.close()
        ctx.memory("pipeline_closed")


def run_render_plan(root: Path, ctx: JobContext, request: dict) -> dict:
    from yue2 import SymbolicPlan

    plan_dir = within(root / "outputs" / "jobs", Path(request["plan_dir"]))
    verify_hash_manifest(
        plan_dir, "plan_manifest.json", {"plan.json", "abc_tokens.npy", "prefix.npy"},
    )
    exact = bool(request.get("exact", True)) and not request.get("abc")
    if not exact:
        generated = dict(request)
        if not generated.get("abc"):
            generated["abc"] = (plan_dir / "score.abc").read_text(encoding="utf-8")
        generated["candidates"] = 1
        return run_generate(root, ctx, generated)

    plan = SymbolicPlan.load(plan_dir)
    destination = ctx.job_dir / "artifacts" / "song"
    pipe = create_pipe(root, request)
    pipe.on_stage_progress, pipe.on_memory = ctx.progress, ctx.memory
    ctx.root = root
    try:
        check_plan(plan, pipe.weights)
        generated = {**request, **plan.request.to_dict()}
        receipt, result = generate_one(pipe, ctx, generated, destination, plan.request.seed, initial_plan=plan)
        return {"audio": str(destination / "audio.flac"), "artifact_dir": str(destination),
                "truncated": result.truncated, "abc": result.abc, "audio_seconds": receipt["audio_seconds"],
                "stages": receipt.get("timing", {}).get("stages")}

    finally:
        pipe.close()
        ctx.memory("pipeline_closed")


def verify_doctor_models(root: Path, request: dict) -> tuple[str, dict]:
    """Check the selected backbone, or the stock bundle and every installed standalone backbone."""
    from .model_verify import verify_bundle

    name = yue2_models.selected(request)
    folder = yue2_models.model_directory(root, strict=True)
    if "yue2_model" in request:
        yue2_models.provenance(root, name, vae=True)
        return name, {key: yue2_models.inspect_files(folder, key, full=True) for key in (name, yue2_models.VAE)}

    standalone = [key for key in yue2_models.STANDALONE if (folder / key / "model.safetensors").is_file()]
    if standalone and not (folder / yue2_models.DEFAULT / "model.safetensors").exists():
        name = standalone[0]
        yue2_models.provenance(root, name, vae=True)
        verified = {yue2_models.VAE: yue2_models.inspect_files(folder, yue2_models.VAE, full=True)}
    else:
        verified = verify_bundle(root, progress=False)
    for key in standalone:
        verified[key] = yue2_models.inspect_files(folder, key, full=True)
    return name, verified


def run_doctor(root: Path, ctx: JobContext, request: dict) -> dict:
    import importlib.metadata

    import torch

    ctx.update("doctor")
    if not torch.cuda.is_available():
        raise RuntimeError("自检失败：未检测到 CUDA/HIP 兼容 GPU")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("自检失败：GPU 不支持 BF16")
    name, verified = verify_doctor_models(root, request)
    packages = {name: importlib.metadata.version(name) for name in
                ("torch", "transformers", "huggingface-hub", "safetensors", "tiktoken", "soundfile")}
    hip_version = getattr(torch.version, "hip", None)
    result = {
        "versions": packages,
        "torch_cuda": torch.version.cuda,
        "torch_hip": hip_version,
        "accelerator": f"ROCm/HIP {hip_version}" if hip_version else f"CUDA {torch.version.cuda}",
        "cuda_available": True,
        "bf16_supported": True,
        "gpu": torch.cuda.get_device_name(0),
        "model": verified[name], "yue2_model": name,
        "backbones": {key: verified[key] for key in yue2_models.DEPTH if key in verified},
        "vae": verified["YuE2-Vae"],
        "sheetsage": verified.get("SheetSage2"),
        "mert": verified.get("MERT-v2-FullSong"),
    }
    atomic_json(ctx.job_dir / "artifacts" / "doctor.json", result)
    return result


HANDLERS = {
    "generate": run_generate,
    "plan": run_plan,
    "render_plan": run_render_plan,
    "semantic": run_semantic,
    "synthesize": run_synthesize,
    "decode": run_decode,
    "doctor": run_doctor,
}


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
    try:
        ctx.update("starting", pid=os.getpid())
        add_upstream(root)
        result = HANDLERS[job["kind"]](root, ctx, job.get("request", {}))
        ctx.finish(result=result)
        return 0
    except BaseException as exc:
        ctx.fail(exc)
        return 130 if isinstance(exc, (InterruptedError, KeyboardInterrupt)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
