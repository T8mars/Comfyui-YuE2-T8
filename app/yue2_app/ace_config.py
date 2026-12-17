"""Offline ACE Flash integration. No ComfyUI host or GPU imports in the service."""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

from .io import atomic_json, within, json_file_lock
from .settings import model_directory

KINDS = {"ace_generate", "ace_score", "ace_plan", "ace_cover", "ace_retake",
         "ace_preview", "ace_resume", "ace_transcribe"}
TRAINING = {"ace_train", "ace_compare", "ace_merge"}
KINDS.update(TRAINING)
PRECISIONS = ("int8", "int4", "bf16")
VERSION = "1.6.0"
COMPONENT = Path(__file__).resolve().parents[2] / "vendor" / "ace_flash"


def read(path, default=None):
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8-sig"))


def settings_path(root):
    return root / "userdata/ace/settings.json"


def settings(root):
    return {"enabled": True, "model_directory": "", "runtime_directory": "",
            **read(settings_path(root), {})}


def location(root, value):
    if not isinstance(value, str) or not value.strip() or value.startswith(("\\\\", "//")):
        raise ValueError("请选择本地目录")
    return (root / Path(value.strip())).resolve()


def configure(root, data):
    if not isinstance(data, dict) or set(data) - {"enabled", "runtime_directory", "model_directory"}:
        raise ValueError("无效的 ACE 设置")
    values = {**settings(root), **data}
    if type(values["enabled"]) is not bool:
        raise ValueError("请选择是否启用 ACE")
    for k in ("runtime_directory", "model_directory"):
        v = values[k]
        if not isinstance(v, str):
            raise ValueError("目录格式错误")
        values[k] = v.strip()
        if values[k]:
            location(root, v)
    atomic_json(settings_path(root), values)
    return diagnostics(root)


def resolve(root):
    cfg = settings(root)
    home = location(root, cfg["runtime_directory"] or os.environ.get("AMF_HOME") or "components/ace")
    model = cfg["model_directory"] or os.environ.get("AMF_MODELS")
    if model:
        folder = location(root, model)
    else:
        folder = model_directory(root, strict=False) / "ace_music_v1_flash"
        if not (folder / "config.json").is_file() and (home / "models/config.json").is_file():
            folder = home / "models"
    return home, folder.resolve()


def runtime_paths(home):
    return {"engine": home / "engine", "notation": home / "notation",
            "transcription": home / "sheetsage2/.venv"}


def python_for(base):
    return base / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def relocate(root, home):
    """Repair only the packaged, movable virtual environments. Never edit a user's external kit."""
    if os.name != "nt" or home != (root / "components/ace").resolve() or not (home / "studio-portable.json").is_file():
        return
    with json_file_lock(root / "userdata/ace/relocation"):
        for key, folder in runtime_paths(home).items():
            path = folder / "pyvenv.cfg"
            if not path.is_file():
                continue
            minor = "3.11" if key == "transcription" else "3.13"
            base = next((d for d in (home / "python").glob(f"cpython-{minor}.*-windows-*")
                         if (d / "python.exe").is_file()), None)
            if not base:
                raise ValueError("ACE 便携 Python 缺失 " + minor)
            before = path.read_text(encoding="utf-8-sig")
            after = re.sub(r"(?m)^home\s*=.*$", lambda _: "home = " + str(base), before)
            if before != after:
                tmp = within(home, path.with_suffix(".new"))
                tmp.write_text(after, encoding="utf-8")
                tmp.replace(path)


def diagnostics(root, verify=False):
    from vendor.ace_flash.amf.assets import inspect_models, check_drafter_cache
    home, models = resolve(root)
    cfg = settings(root)
    rt = {k: python_for(p).is_file() for k, p in runtime_paths(home).items()}
    rt["transcription"] &= all((home / "sheetsage2" / d / "model.safetensors").is_file()
                               for d in ("SheetSage2", "MERT-v2-FullSong"))
    reports = {}
    for precision in PRECISIONS:
        info = inspect_models(models, precision, verify=verify)
        missing, invalid = check_drafter_cache(models, precision, verify)
        info["drafter"] = not missing and not invalid and (models / "drafter/model.safetensors").is_file()
        if info["drafter"] and verify:
            from vendor.ace_flash.amf.assets import MANIFEST, check_hash
            info["drafter"] = all((models / m["name"]).is_file() and check_hash(models / m["name"], m)
                                  for m in MANIFEST if m["name"].startswith("drafter/"))
        reports[precision] = info
    return dict(settings=cfg, home=str(home), models=str(models), runtime=rt, precisions=reports,
                version=VERSION, ready=cfg["enabled"] and rt["engine"] and any(i["ready"] for i in reports.values()))


def worker_environment(root):
    home, models = resolve(root)
    relocate(root, home)
    cache = root / "cache/ace"
    if os.name == "nt":
        # CUDA extension loaders on Windows can still use ANSI getenv().
        import hashlib
        if not str(cache).isascii() or " " in str(cache):
            cache = Path(os.environ["TEMP"]) / "T8Studio" / hashlib.sha256(str(root).encode()).hexdigest()[:16]
        paths = [str(Path(p).resolve()) if p and not p.isascii() and Path(p).exists() else p
                 for p in os.environ.get("PATH","").split(os.pathsep)]
        os.environ["PATH"] = os.pathsep.join(paths)
        os.environ["HF_MODULES_CACHE"] = str(cache / "hf_modules")
        os.environ["VLLM_CONFIG_ROOT"] = str(cache / "vllm-config")
    os.environ.update(AMF_HOME=str(home), AMF_PYTHON=str(python_for(home / "engine")),
                      AMF_MODELS=str(models), AMF_SHEETSAGE2=str(home / "sheetsage2"),
                      AMF_DATA=str(root / "userdata/ace/library"), VLLM_CACHE_ROOT=str(cache / "vllm"),
                      TRITON_CACHE_DIR=str(cache / "triton"), TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
                      HF_HOME=str(cache / "huggingface"), OMP_NUM_THREADS="8",
                      PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    for name in ("ACEMUSIC_ABC2MIDI", "ACEMUSIC_ABC2XML", "PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"):
        os.environ.pop(name, None)


def parent(root, request):
    job_id = request.get("parent_job", "")
    if not isinstance(job_id, str) or not re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{8}", job_id):
        raise ValueError("缺少原任务")
    folder = within(root / "outputs/jobs", root / "outputs/jobs" / job_id)
    old = read(folder / "job.json", {})
    state = read(folder / "status.json", {})
    if old.get("kind") not in KINDS or old["request"].get("project_id", "") != request.get("project_id", ""):
        raise ValueError("原任务不属于当前项目")
    return old, state


def normalize(root, kind, request):
    if not isinstance(request,dict) or kind not in KINDS:
        raise ValueError("无效的 ACE 任务")
    try:
        return _normalize(root,kind,request)
    except (TypeError, OverflowError, AttributeError) as exc:
        raise ValueError("ACE 参数类型有误，请检查输入和运行设置") from exc


def _normalize(root, kind, request):
    from vendor.ace_flash.amf.controller import user_options, bounded_int
    from vendor.ace_flash.amf.prompts import validate_score, retake_prefix, clean_text
    from vendor.ace_flash.amf.store import key
    check = diagnostics(root)
    if not check["settings"]["enabled"]:
        raise ValueError("请先启用 ACE Flash")
    project = request.get("project_id") or ""
    if not isinstance(project,str):
        raise ValueError("项目编号格式错误")
    if project:
        from .asset_library import AssetLibrary
        AssetLibrary(root).get_project(project)
    base = {"project_id": project, "_local_references": request.get("_local_references", [])}
    if kind in TRAINING:
        from .ace_training import normalize
        return normalize(root, kind, request, base, check)
    if kind in {"ace_resume", "ace_retake"}:
        old, status = parent(root, request)
        base.update(parent_job=old["id"], style=old["request"].get("style", ""),
                    lyrics=old["request"].get("lyrics", ""))
        if not check["ready"]:
            raise ValueError("请先恢复原 ACE 环境与模型")
        if kind == "ace_resume":
            if status["status"] != "paused" or not status.get("resumable") or not (status.get("paused_ids") or status.get("finished_ids")):
                raise ValueError("仅已暂停且存档有效的 ACE 会话可续作")
            return dict(base, sessions=[key(x) for x in status["paused_ids"]], finished=[key(x) for x in status.get("finished_ids",[])])
        sid = key(request.get("session"))
        candidate = next((x for x in (status.get("result") or {}).get("candidates", [])
                          if x.get("session") == sid and x.get("retake")), None)
        if not candidate or status.get("archive_removed") or status.get("resumed_by"):
            raise ValueError("原会话没有可重做的有效存档")
        cut = {"seed": bounded_int("seed", request.get("seed", -1), -1, 0xffffffff)}
        if ("abc_prefix" in request)==("seconds" in request):
            raise ValueError("请指定一个时间切点或小节前缀")
        if "abc_prefix" in request:
            if not candidate.get("bar_retake"):
                raise ValueError("需要原生生成的 ABC 乐谱")
            cut["abc_prefix"] = retake_prefix(candidate["score"], request["abc_prefix"])
        else:
            if type(request.get("seconds")) not in (int,float,str):
                raise ValueError("请指定有效的时间切点")
            seconds = float(request.get("seconds", -1))
            if not 0 <= seconds <= candidate.get("audio_seconds", 0):
                raise ValueError("切点超出原曲")
            cut["seconds"] = seconds
        return dict(base, session=sid, cut=cut)
    score = clean_text(request.get("score", ""), "score")
    if len(score.encode()) > 250000 or re.search(r"(?im)^\s*(?:%%|I:\s*)abc-include", score):
        raise ValueError("ABC 上限为 250 KB，不能引用外部文件")
    validate_score(score)
    if kind == "ace_preview":
        if request.get("view","staff") not in ("staff","roll"):
            raise ValueError("请选择五线谱或钢琴卷帘")
        if not score or not check["runtime"]["notation"]:
            raise ValueError("请检查 ABC 和 ACE 记谱组件")
        return dict(base, score=score, page=bounded_int("page", request.get("page", 1), 1, 10000),
                    view="staff" if request.get("view", "staff") == "staff" else "roll")
    if kind == "ace_transcribe":
        if not check["runtime"]["transcription"] or not check["runtime"]["engine"]:
            raise ValueError("ACE 可选转谱组件未安装，请使用工作台转谱")
        file = within(root / "uploads", Path(request.get("source_path", "")))
        if file.suffix.lower() not in {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac"} or not file.is_file():
            raise ValueError("请先选择原曲")
        return dict(base, source_path=str(file))
    if not check["ready"]:
        raise ValueError("ACE 推理环境或模型不完整，请查看「模型与设置」")
    if kind == "ace_cover" and not score:
        raise ValueError("请先选择参考乐谱或对音频转谱")
    cfg = request.get("runtime",{})
    if not isinstance(cfg, dict) or set(cfg) - {"precision","runtime","staged","low_vram","drafter","loop_depth",
                                                 "kv_mib","gpu_share","audio_gib","gpu","decoder_half","split_vocab"}:
        raise ValueError("ACE 运行参数无效")
    cfg = {"runtime": "vllm", "precision": "auto", "drafter": False, **cfg}
    if request.get("adapter_aux") and not request.get("adapter"):
        raise ValueError("请先选择主 LoRA")
    if request.get("adapter"):
        from .ace_training import runtime
        runtime(root, kind, request, cfg, score)
    if cfg["runtime"] not in ("vllm","transformers") or cfg["precision"] not in (*PRECISIONS,"auto"):
        raise ValueError("不支持的后端或精度")
    if cfg["runtime"] == "transformers" and (cfg["precision"] not in ("auto","bf16") or cfg["drafter"]):
        raise ValueError("Transformers 仅支持 BF16 且需关闭草稿模型")
    selected = "bf16" if cfg["runtime"] == "transformers" else cfg["precision"]
    if selected != "auto" and not check["precisions"][selected]["ready"]:
        raise ValueError("缺少选定精度的 ACE 权重 " + selected)
    if cfg["drafter"] and selected != "auto" and not check["precisions"][selected]["drafter"]:
        raise ValueError("草稿缓存未就绪，请关闭草稿模型")
    for field in ("staged","low_vram","drafter","decoder_half","split_vocab"):
        if field in cfg and type(cfg[field]) is not bool:
            raise ValueError("请检查 " + field)
    for name, hi in (("kv_mib",131072),("gpu_share",1),("audio_gib",128),("gpu",63),("loop_depth",3)):
        if name in cfg and (type(cfg[name]) not in (float,int) or not (1 if name=="loop_depth" else 0) <= cfg[name] <= hi
                            or (name in ("kv_mib","gpu","loop_depth") and type(cfg[name]) is not int)):
            raise ValueError("请检查 " + name)
    for field in ("instrumental", "write_score"):
        if field in request and type(request[field]) is not bool:
            raise ValueError("请检查 " + field)
    if request.get("style_model_asset_id"):
        raise ValueError("YuE2 风格模型无法在 ACE 中使用")
    caption = clean_text(request.get("style", request.get("caption", "")), "caption")
    lyrics = "" if request.get("instrumental") else clean_text(request.get("lyrics", ""), "lyrics")
    if kind in {"ace_plan","ace_score"}:
        score = ""
    raw = {k: request[k] for k in ("bpm","duration","max_duration","keyscale","timesignature","sampling","sampler",
                                      "steps","cfg_scale","redo","score_batch","streaming","concurrency") if k in request}
    if raw.get("timesignature") not in (None,""):
        if type(raw["timesignature"]) not in (int,str):
            raise ValueError("拍号格式错误")
        raw["timesignature"]=str(raw["timesignature"]).strip()
    if "keyscale" in raw and raw["keyscale"] is not None:
        raw["keyscale"]=clean_text(raw["keyscale"],"keyscale")
    opts = user_options(dict(raw, caption=caption, lyrics=lyrics, score=score,
                  seed=request.get("seed",-1), batch=bounded_int("batch", request.get("batch",1),1,4),
                  abc=kind=="ace_score" or bool(score or (kind!="ace_plan" and (request.get("write_score") or cfg.get("lora",{}).get("task") == "abc"))),
                  music=kind not in {"ace_score","ace_plan"}))
    if kind in {"ace_generate", "ace_cover"} and opts.get("sampler", "ab3") == "ab3" and opts.get("steps") == 1:
        raise ValueError("AB3 需要至少 2 个采样步。填 0 使用默认值，或选择 Euler。")
    if opts.get("cfg_scale") is None or opts.get("cfg_scale")=="":
        opts.pop("cfg_scale",None)
    if float(opts.get("cfg_scale", 1)) != 1 or any(float(opts.get(k) or 0)>600 for k in ("duration","max_duration")):
        raise ValueError("ACE 时长不得超过 600 秒，CFG 必须为 1")
    return dict(base, style=caption, lyrics=lyrics, abc=score, runtime=cfg, options=opts,
                instrumental=bool(request.get("instrumental")))
