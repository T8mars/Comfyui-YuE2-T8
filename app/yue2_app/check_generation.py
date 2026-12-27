"""Offline YuE2 generation preflight. No service, downloads or model allocation."""
from __future__ import annotations

import argparse
import io
import os
import sys


def check_imports():
    # Import native extensions and the lazy model classes used by the actual worker.
    import numpy as np
    import soundfile as sf
    import torch
    import tiktoken
    from accelerate import init_empty_weights
    from safetensors.torch import load_file

    from . import core_worker, service
    from .config import ROOT
    core_worker.add_upstream(ROOT)
    from yue2 import YuE2ForCausalLM, YuE2Pipeline, YuE2VAE
    from yue2.nar import synthesize

    samples = np.array([[0.125, -0.25], [0, 0]], dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, samples, 48000, format="FLAC")
    buf.seek(0)
    decoded, rate = sf.read(buf, dtype="float32")
    if rate != 48000 or not np.array_equal(samples, decoded):
        raise RuntimeError("双声道 FLAC 读写自检失败，请检查 soundfile / libsndfile")
    return torch


def check_device(torch) -> str:
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到 CUDA/HIP 设备，请检查驱动、容器的 GPU 分配和 PyTorch 构建版本")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("当前设备或 PyTorch 构建不支持 BF16")
    # Detect driver or architecture mismatches that only surface on a real kernel.
    value = torch.ones((16, 16), device="cuda", dtype=torch.bfloat16)
    if not ((value @ value) == 16).all().item():
        raise RuntimeError("BF16 矩阵乘法结果异常")
    hip = getattr(torch.version, "hip", None)
    backend = f"ROCm/HIP {hip}" if hip else f"CUDA {torch.version.cuda}"
    free, total = torch.cuda.mem_get_info()
    return (f"{backend} | {torch.cuda.get_device_name()} | BF16 OK | "
            f"{free / 2**30:.1f}/{total / 2**30:.1f} GiB free")


def check_model(name: str) -> None:
    from .config import ROOT, model_paths
    from .core_worker import verify_doctor_models
    from yue2.tokenization_yue2 import YuE2TextTokenizer

    verify_doctor_models(ROOT, {"yue2_model": name})
    model = model_paths(ROOT, yue2_model=name)["model"]
    tokenizer = YuE2TextTokenizer(model / "qwen.tiktoken")
    text = "YuE2 歌词"
    if tokenizer.decode(tokenizer.encode(text)) != text:
        raise RuntimeError("分词器自检失败")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--imports-only", action="store_true", help="only check dependencies and FLAC, no GPU")
    mode.add_argument("--model", metavar="BACKBONE",
                      help="also verify the selected model, VAE and tokenizer")
    args = parser.parse_args(argv)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    print(f"Python {sys.version.split()[0]} | {sys.executable}")
    stage = "依赖检查"
    try:
        torch = check_imports()
        print(f"PyTorch {torch.__version__} | YuE2 imports OK | stereo FLAC OK")
        if args.imports_only:
            return 0
        from . import yue2_models
        if args.model is not None:
            stage = "底模名称检查"
            yue2_models.selected({"yue2_model": args.model})
        stage = "GPU 检查"
        print(check_device(torch))
        if args.model:
            stage = "模型检查"
            check_model(args.model)
            print(f"{args.model} + {yue2_models.VAE} SHA-256 OK | tokenizer OK")
    except Exception as exc:
        print(f"{stage}失败 / {type(exc).__name__}: {exc}", file=sys.stderr)
        if stage == "依赖检查":
            print("请用节点的独立运行环境运行，先安装匹配硬件的 PyTorch，再检查 "
                  "requirements-generation.txt 中的依赖。", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
