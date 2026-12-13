"""Run SheetSage2 on one song for a cover, with SheetSage2's own Python.

ACE Music V1 Flash does not import SheetSage2: it runs this file with the Python of the
environment the user installed SheetSage2 into, so the two sets of dependencies never meet.
The file uses nothing from this repository.

The SheetSage2 folder holds ``SheetSage2/`` (from ``m-a-p/SheetSage2``) and, when the user
downloaded it there, ``MERT-v2-FullSong/`` (its encoder, ``m-a-p/MERT-v2-FullSong``);
otherwise SheetSage2 finds the encoder in the Hugging Face cache.

    python sheetsage2_runner.py --root FOLDER --check
    python sheetsage2_runner.py --root FOLDER --audio song.mp3 --out DIR

Both write one JSON object to ``--result`` (default: standard output).
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def device_name(torch):
    """The GPU when there is one: CUDA, then Apple's Metal; otherwise the CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def enable_musa():
    """Load Moore Threads' compatibility layer before torch, when it is installed.

    SheetSage2 runs in its own environment, so this file cannot import this repository's
    helper. The two imports must precede ``import torch``: importing the layer afterwards
    no longer redirects ``torch.cuda``. Without torch_musa nothing changes.
    """
    from importlib.util import find_spec
    import os

    if find_spec("torch_musa") is None:
        return
    try:
        import torch_musa  # noqa: F401
        os.environ.setdefault("TORCHADA_FORCE_CUDA_AVAILABLE", "1")
        import torchada  # noqa: F401
    except Exception:
        return


def audio_seconds(path):
    """Length of the song, read the way SheetSage2 reads audio: FFmpeg through torchaudio."""
    try:
        import torchaudio

        info = torchaudio.info(str(path), backend="ffmpeg")
        return info.num_frames / info.sample_rate
    except Exception:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
            capture_output=True,
            text=True,
        )
        return float(probe.stdout.strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="check the installation without transcribing")
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--melody-only", action="store_true")
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    model_dir = args.root / "SheetSage2"
    encoder_dir = args.root / "MERT-v2-FullSong"

    enable_musa()
    import torch
    import transformers
    from transformers import AutoModel

    if args.check:
        missing = [
            name for name in ("config.json", "model.safetensors", "infer.py") if not (model_dir / name).is_file()
        ]
        result = {
            "ok": not missing,
            "missing": [f"SheetSage2/{name}" for name in missing],
            "encoder": "MERT-v2-FullSong" if (encoder_dir / "model.safetensors").is_file() else "huggingface cache",
            "device": device_name(torch),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "python": sys.version.split()[0],
        }
    else:
        device = device_name(torch)
        started = time.perf_counter()
        extra = {"base_model_path": str(encoder_dir)} if (encoder_dir / "model.safetensors").is_file() else {}
        model = AutoModel.from_pretrained(str(model_dir), trust_remote_code=True, **extra).eval().to(device)
        loaded = time.perf_counter()
        output = model.transcribe(str(args.audio), output_dir=str(args.out), melody_only=args.melody_only)
        # ComfyUI modification. Preserve the original timed exports and report any repair.
        problem = output.get("abc_error")
        if problem and "subbeat grid" in str(problem) and not args.melody_only:
            from grid_repair import rebuild
            try:
                abc, removed = rebuild(args.root, args.out)
            except Exception as exc:
                output["abc_error"] = f"{problem} (grid retry: {exc})"
            else:
                output.update(abc=abc, abc_error=None, warnings=[
                    *(output.get("warnings") or []),
                    f"SheetSage2 omitted {removed} sub-grid event(s) and revalidated the score. {problem}",
                ])
        result = {
            "abc": output.get("abc") or "",
            "abc_error": output.get("abc_error"),
            "warnings": output.get("warnings") or [],
            "device": device,
            "seconds": audio_seconds(args.audio),
            "load_seconds": round(loaded - started, 1),
            "transcribe_seconds": round(time.perf_counter() - loaded, 1),
        }
    text = json.dumps(result, ensure_ascii=False)
    if args.result:
        args.result.write_text(text, encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
