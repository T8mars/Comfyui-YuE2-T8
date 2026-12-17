"""Render a native IMAGE and a timing guide as AUDIO with no browser dependency."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from .assets import NO_WINDOW, RUNTIME
from .prompts import clean_text


def roll(events, page, duration):
    from PIL import Image, ImageDraw

    lo = max(0, min((e[2] for e in events), default=60) - 2)
    hi = min(127, max((e[2] for e in events), default=60) + 2)
    step = max(9, min(33, 800 // (hi - lo + 1)))
    height = (hi - lo + 1) * step + 50
    image = Image.new("RGB", (1520, height), "#121720")
    draw = ImageDraw.Draw(image)
    start = (page - 1) * 30
    span = min(duration - start, 30)

    def x(t):
        return round(68 + 1430 * (min(1, max(0, (t - start) / span))))

    for pitch in range(lo, hi + 1):
        y = 34 + (hi - pitch) * step
        shade = "#192332" if pitch % 12 in (1, 3, 6, 8, 10) else "#263449"
        draw.rectangle((2, y, 1518, y + step - 2), fill=shade)
        if pitch % 12 == 0:
            draw.text((12, y), f"C{pitch // 12 - 1}", fill="#dde5f4")
    for i in range(int(span) + 1):
        t = start + i
        draw.line((x(t), 32, x(t), height - 14), fill="#3c4c61")
        draw.text((x(t) - 5, 10), f"{t}s", fill="#ccd7ed")
    for t, d, pitch, voice in events:
        if t + d <= start or t >= start + span:
            continue
        y = 34 + (hi - pitch) * step
        draw.rounded_rectangle(
            (x(t), y + 1, max(x(t) + 1, x(t + d) - 2), y + step - 2),
            radius=2,
            fill=("#61dacc", "#ffb776", "#9eb6ff", "#d9a0ff")[voice % 4],
        )
    return image


def guide(events, duration):
    import numpy as np
    import torch

    rate = 48000
    result = np.zeros(int(duration * rate + 0.5) + 1, dtype=np.float32)
    for start, seconds, midi, _ in events:
        first = round(start * rate)
        n = min(round((start + seconds) * rate), len(result)) - first
        if n < 1:
            continue
        # Limit the working array for sustained notes.
        for offset in range(0, n, rate * 4):
            j = min(n, offset + rate * 4)
            # Float32 phases lose pitch accuracy during long sustained notes.
            t = np.arange(offset, j, dtype=np.float64) / rate
            phase = t * (2 * np.pi * 440 * 2 ** ((midi - 69) / 12))
            envelope = np.minimum(1, t * 120) * np.minimum(1, np.maximum(0, (seconds - t) * 40))
            result[first + offset : first + j] += envelope * (np.sin(phase) + 0.15 * np.sin(phase * 2))
    result *= 0.78 / max(1, float(np.max(np.abs(result))))
    return {"sample_rate": rate, "waveform": torch.from_numpy(result[:-1]).reshape(1, 1, -1).expand(1, 2, -1)}


def preview(abc, view, page, *, metrics=None):
    import numpy as np
    import torch
    from PIL import Image

    abc = clean_text(abc, "score")
    if not abc or len(abc.encode()) > 250000 or re.search(r"(?im)^\s*(?:%%|I:\s*)abc-include", abc):
        raise ValueError("请提供有效的 ABC 乐谱，最大 250 KB，不能引用外部文件。")
    py = RUNTIME / "notation" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not py.exists():
        raise RuntimeError("乐谱预览需要可选组件，请在插件目录执行 python setup.py --notation")
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        src = folder / "score.abc"
        src.write_text(abc.strip() + "\n", "utf-8")
        proc = subprocess.run(
            [str(py), str(Path(__file__).with_name("notation.py")), str(src), view, temp, str(page)],
            cwd=temp,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            timeout=90,
            creationflags=NO_WINDOW,
            env=dict(os.environ, PYTHONUTF8="1", PYTHONNOUSERSITE="1"),
        )
        if proc.returncode:
            raise ValueError(
                "ABC 乐谱预览失败，请检查乐谱、页码和 --notation 环境。\n"
                + proc.stderr.decode("utf-8", "replace")[-440:]
            )
        data = json.loads((folder / "guide.json").read_text("utf-8"))
        events = data["events"]
        if metrics is not None:
            metrics.update(seconds=data["duration"], beats=data["beats"], measures=data["measures"], notes=len(events))
        duration = data["duration"]
        if view == "staff":
            with Image.open(folder / "sheet.png") as sheet:
                img = sheet.convert("RGB")
        else:
            img = roll(events, page, duration)
        return (
            torch.from_numpy(np.array(img, dtype=np.float32) / 255.0).unsqueeze(0),
            guide(events, duration),
            data["pages"],
        )
