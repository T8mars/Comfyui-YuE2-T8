"""Per-library training actions for native nodes and offline tools."""

from __future__ import annotations

from collections import deque
from importlib import import_module
import json
from pathlib import Path
from queue import Empty, Queue
import re
import secrets
import subprocess
import sys
import tempfile
from threading import Lock, Thread
import uuid

from .assets import NO_WINDOW, choose_root, files

_guard = Lock()


def module(name):
    parent = __package__.rpartition(".")[0]
    return import_module(f"{parent + '.' if parent else ''}engine.acemusic.finetune.{name}")


def home(controller):
    root = controller.out.resolve()
    path = root / "training"
    for folder in (path, path / "datasets", path / "adapters", path / "comparisons", path / "merged"):
        if folder.resolve() != folder:
            raise ValueError("Training data must stay inside this library")
    return path


def sources(sessions, get, directory):
    for sid in dict.fromkeys(re.split(r"[,，;\s]+", sessions.strip())):
        if not sid:
            continue
        job = get(sid)
        lineage = {sid}
        current = job
        while current.get("source"):
            origin = current["source"]
            if origin in lineage:
                raise ValueError("Circular session ancestry")
            lineage.add(origin)
            try:
                current = get(origin)
            except KeyError:
                break
        if job.get("source"):
            job = dict(job, source=origin)
        yield directory(sid), job


def prepare(c, task, sessions, rights, validation, seed, abc_pairs, models, check):
    with c.media_lock:
        return module("data").prepare(
            home(c),
            task,
            sources(sessions, c.store.get, c.store.directory),
            rights,
            validation,
            seed,
            json.loads(abc_pairs) if abc_pairs.strip() else None,
            choose_root(models),
            check,
        )


def isolated(options, progress, check):
    # Only a JSON request goes to the child. Paths and interpreter come from the local installation.
    command = [sys.executable, "-u", str(Path(__file__).with_name("train_worker.py"))]
    events = Queue()
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, creationflags=NO_WINDOW
    ) as proc:

        def reader():
            try:
                for line in proc.stdout:
                    events.put(line.decode("utf-8", "replace").strip())
            finally:
                events.put(None)

        tail = deque(maxlen=14)
        result = None
        thread = Thread(target=reader, daemon=True)
        thread.start()
        try:
            proc.stdin.write((json.dumps(options) + "\n").encode())
            proc.stdin.close()
            while True:
                check()
                try:
                    line = events.get(timeout=0.2)
                except Empty:
                    continue
                if line is None:
                    break
                if line.startswith("AMF_TRAIN "):
                    event = json.loads(line[10:])
                    if event["stage"] == "done":
                        result = event["adapter"]
                    else:
                        progress(event)
                else:
                    tail.append(line[-1000:])
            if proc.wait() or not result:
                raise RuntimeError("ACE training worker failed\n" + "\n".join(tail))
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            thread.join()
    path = module("data").child(Path(options["home"]) / "adapters", result, ".json")
    return json.loads(path.read_text("utf-8"))


def exclusive(c, run):
    if not _guard.acquire(blocking=False):
        raise RuntimeError("An ACE training or comparison job is already active")
    try:
        with c.media_lock:
            with c.lock:
                if c.warm_waiters:
                    raise RuntimeError("Wait for ACE model loading to finish")
                c.release()
                c.busy_media += 1
            try:
                return run()
            finally:
                with c.lock:
                    c.busy_media -= 1
    finally:
        _guard.release()


def train(c, dataset, models, execution, progress, check, **opts):
    options = dict(home=str(home(c)), models=str(choose_root(models)), dataset_id=dataset.strip(), **opts)
    module("data").dataset(options["home"], options["dataset_id"])

    def run():
        if execution == "worker":
            return isolated(options, progress, check)
        if execution != "in process":
            raise ValueError("Unknown training mode")
        return module("trainer").train(**options, progress=progress)

    return exclusive(c, run)


def load(c, identifier, strength, runtime=None):
    info, _ = module("adapter").read(home(c), identifier.strip())
    cfg = dict(runtime or {})
    if cfg.get("runtime", "comfy") != "comfy" or cfg.get("precision", "bf16") != "bf16":
        raise ValueError("Connect AMF_Load with runtime=comfy and precision=bf16")
    if not -2 <= strength <= 2:
        raise ValueError("Invalid strength")
    cfg.update(runtime="comfy", precision="bf16", loop_depth=info["depth"])
    cfg.pop("lora", None)
    if strength:
        cfg["lora"] = dict(id=identifier.strip(), task=info["task"], sha256=info["sha256"], strength=strength)
    return c.select(cfg)


def merge(c, identifier, strength, models, check):
    root = home(c)
    target = root / "merged" / uuid.uuid4().hex
    with c.media_lock:
        return module("merge").export(
            root, choose_root(models), target, identifier.strip(), strength, files("bf16"), check
        )


def score_audio(text):
    from .notation import parse, render
    from .sheet import guide

    with tempfile.TemporaryDirectory() as tmp:
        song = parse(text)
        render(song, "piano roll", Path(tmp), 1)
        data = json.loads((Path(tmp) / "guide.json").read_text("utf-8"))
    stats = dict(
        parsed=True, quarter_beats=float(song.highestTime), seconds=data["duration"], notes=len(data["events"])
    )
    return guide(data["events"], data["duration"]), stats


def compare(c, identifier, strength, models, seed, device, split, index, seconds, steps, check):
    root = home(c)

    def run():
        return module("compare").paired(
            root,
            choose_root(models),
            identifier.strip(),
            strength,
            seed,
            device,
            split=split,
            index=index,
            seconds=seconds,
            steps=steps,
            check=check,
        )

    a, b, report = exclusive(c, run)
    reverse = bool(secrets.randbits(1))
    if report["task"] != "abc":
        # The decoder can overshoot full scale. Use the same attenuation on both sides.
        peak = max(float(a.abs().max()), float(b.abs().max()))
        report["common_gain"] = 1 / max(1.0, peak)
    outputs = []
    for name, value in zip(("A", "B"), (b, a) if reverse else (a, b)):
        if report["task"] == "abc":
            try:
                audio, metrics = score_audio(value)
            except ImportError as exc:
                raise RuntimeError("ABC listening requires music21 in ComfyUI") from exc
            except Exception as exc:
                audio, metrics = None, dict(parsed=False, error=str(exc))
            report[name] = dict(abc=value, **metrics)
        else:
            audio = dict(waveform=(value.T * report["common_gain"]).unsqueeze(0).contiguous(), sample_rate=48000)
        outputs.append(audio)
    identifier = uuid.uuid4().hex
    folder = root / "comparisons"
    folder.mkdir(parents=True, exist_ok=True)
    report["comparison"] = identifier
    data = module("data")
    data.json_write(data.child(folder, identifier, ".json"), dict(**report, adapted="A" if reverse else "B"))
    return outputs, report


def rate(c, comparison, preference, timbre, clarity, beat, distortion):
    data = module("data")
    folder = home(c) / "comparisons"
    path = data.child(folder, comparison.strip(), ".json")
    key = json.loads(path.read_text("utf-8"))
    result = dict(
        comparison=comparison.strip(),
        adapted=key["adapted"],
        preference=preference,
        timbre=timbre,
        clarity=clarity,
        beat=beat,
        distortion=distortion,
    )
    data.json_write(data.child(folder, uuid.uuid4().hex, ".rating.json"), result)
    return result
