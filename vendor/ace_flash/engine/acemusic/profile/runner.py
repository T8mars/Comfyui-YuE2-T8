"""Run the fixed benchmark against the real session pipeline. Rust stores the emitted facts."""

from contextlib import contextmanager
from itertools import groupby
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory, mkdtemp
from threading import Event, Lock, Thread
from time import perf_counter, sleep

from ..host.hardware import detect as detect_hardware
from ..audio_output import committed_pcm, write_audio
from ..backend import worker_commands
from ..options import validate_options
from ..pipeline import Pipeline
from .device import SCHEME_LABEL, Unavailable, configuration, detect, language_model_for, routes, vllm_row_weights
from .memory import MemoryProbe, Sampler
from .metrics import Sample, failure, recommendations, summarize

SUITE = Path(__file__).with_name("suite-v3.json")
LEVELS = (1, 2, 4)
# The public generation defaults may evolve. Keep the same sampling
# and rendering work when two releases are timed on the same machine.
RECIPE = {
    "abc": True,
    "music": True,
    "fixed_window": True,
    "redo": 16,
    "sampler": "ab3",
    "steps": 15,
    "cfg_scale": 1.0,
    "score_batch": 4,
    "sampling": {
        "plan": {"temperature": 1.0, "top_k": 30, "top_p": 0.9, "penalty": 1.0, "window": 0},
        "abc": {"temperature": 0.7, "top_k": 30, "top_p": 0.9, "penalty": 1.005, "window": 100},
        "music": {"temperature": 1.0, "top_k": 100, "top_p": 0.95, "penalty": 1.2, "window": 50},
    },
}


@contextmanager
def scratch(directory, prefix="tmp"):
    """A temporary folder inside ``directory`` that a lingering child cannot fail the run with.

    Windows refuses to delete a file another process still holds, and a model program can
    exit a moment after the worker that started it. A file that stays is scratch data: it
    is retried briefly and then dropped rather than failing a finished measurement.
    """
    folder = Path(mkdtemp(dir=directory, prefix=prefix))
    try:
        yield folder
    finally:
        for attempt in range(10):
            try:
                shutil.rmtree(folder)
                return
            except FileNotFoundError:
                return
            except OSError:
                if attempt == 9:
                    return
                sleep(0.5)


def load_suite(path=SUITE):
    """Reuse the shipped reference prompts and verify their text, identities, order and seeds."""
    suite = json.loads(path.read_text(encoding="utf-8"))
    path = SUITE.parent.parent / "data" / "examples.json"
    examples = {e["id"]: e for e in json.loads(path.read_text(encoding="utf-8"))}
    for case in suite["samples"]:
        example = examples[case["example_id"]]
        case.update(caption=example["caption"], lyrics=example["lyrics"])
    content = json.dumps(suite["samples"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if hashlib.sha256(content.encode()).hexdigest() != suite["sha256"]:
        raise ValueError("The profile prompts have changed since this suite was published")
    return suite


def precision_label(backend, bits, device=None, models=None):
    """What a row's ``bits`` mean here: GGUF formats when llama.cpp samples the tokens.

    A vLLM row loads whichever compressed-tensors scheme it finds, so its label names that
    scheme: an 8-bit row on a card with FP8 kernels but no INT8 export is FP8, not INT8.
    """
    if backend == "configured":
        return "configured"
    if device is not None and language_model_for(backend, device) == "cpp":
        return {4: "Q4_K_M", 8: "Q8_0", 16: "F16"}[bits]
    if backend == "pytorch" and models is not None and device is not None:
        found = vllm_row_weights(models, None, bits, device["gpu"].get("runtime"))
        if found is not None:
            return SCHEME_LABEL[found[1]]
    return {4: "INT4", 8: "INT8", 16: "BF16"}[bits]


def matrix(backends, device=None, models=None):
    rows = []
    for backend in backends:
        # Arbitrary custom worker commands describe just one installed configuration.
        for bits in (None,) if backend == "configured" else (4, 8, 16):
            precision = precision_label(backend, bits, device, models)
            for mode in ("stream", "whole"):
                for concurrency in LEVELS:
                    rows.append(
                        dict(
                            index=len(rows),
                            backend=backend,
                            bits=bits,
                            precision=precision,
                            mode=mode,
                            concurrency=concurrency,
                            status="pending",
                            samples=[],
                        )
                    )
    return rows


def skip_reason(row, failures):
    for previous, stage in failures:
        if previous["backend"] != row["backend"]:
            continue
        heavier_weights = (row["bits"] or 0) > (previous["bits"] or 0)
        # A single AR request exhausting memory rules out a heavier LM in either
        # audio mode. A batched failure still allows the next precision at one request.
        ar_limit = stage == "ar" and (
            (previous["concurrency"] == 1 and heavier_weights)
            or (previous["mode"] == row["mode"] and row["concurrency"] >= previous["concurrency"])
        )
        if stage in ("lm_load", "warmup_ar") or ar_limit:
            return f"OOM in group {previous['index'] + 1} ({stage})"
    return None


class Cancellation:
    """Forward a durable service stop request (the marker file Rust writes) to the running sessions."""

    def __init__(self, marker):
        self.marker = marker
        self.lock = Lock()
        self.running = []
        self.done = Event()
        self.watcher = Thread(target=self.watch, daemon=True)

    def sessions(self, sessions):
        with self.lock:
            self.running = list(sessions)
            self.check()

    def check(self):
        if self.marker.exists():
            for session in self.running:
                session.request_cancel()

    def watch(self):
        while not self.done.wait(0.25):
            with self.lock:
                self.check()

    def __enter__(self):
        self.watcher.start()
        return self

    def __exit__(self, *exc):
        self.done.set()
        self.watcher.join()


class MeasuredPipeline(Pipeline):
    def call_audio(self, name, request):
        try:
            return super().call_audio(name, request)
        except Exception as error:
            error.profile_stage = name
            raise


@contextmanager
def worker_environment(values):
    # Only this isolated benchmark process launches workers in this environment.
    previous = {k: os.environ.get(k) for k in {*values, "ACEMUSIC_WEIGHT_BITS"}}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def log_positions(directory):
    return {p.name: p.stat().st_size for p in directory.glob("*.log")}


def diagnostics(directory, stage, offsets):
    names = ["lm.log"] if stage in ("ar", "lm_load", "warmup_ar") else ["audio.log", "dit.log", "decoder.log"]
    chunks = []
    for name in names:
        path = directory / name
        if path.exists():
            with path.open("rb") as log:
                log.seek(max(offsets.get(name, 0), path.stat().st_size - 8192))
                chunks.append(log.read().decode("utf-8", errors="replace"))
    return "\n".join(chunks)


class Benchmark:
    def __init__(self, args, cancel, send):
        self.args = args
        self.cancel = cancel
        self.send = send
        self.suite = load_suite()
        self.ooms = []
        self.rows = []

    def update(self, row, **changes):
        row.update(changes)
        self.send("row", {"index": row["index"], **changes})

    def progress(self, row, phase, sample_ids=()):
        self.send("progress", dict(index=row["index"], phase=phase, sample_ids=list(sample_ids)))

    def run(self, directory):
        selection = getattr(self.args, "selection", None)
        if selection:
            self.args.backend = selection["backend"]
            if selection["selector"] is not None:
                # This is the isolated measurement process; workers inherit its adapter mask.
                # Each runtime spells the mask its own way; MUSA cards read MUSA_VISIBLE_DEVICES.
                key = {"rocm": "HIP_VISIBLE_DEVICES", "musa": "MUSA_VISIBLE_DEVICES"}.get(
                    selection["runtime"], "CUDA_VISIBLE_DEVICES"
                )
                os.environ[key] = selection["selector"]
                if key == "HIP_VISIBLE_DEVICES":
                    os.environ.pop("ROCR_VISIBLE_DEVICES", None)
            if selection["samples"] != [s["id"] for s in self.suite["samples"]]:
                self.suite = load_suite(SUITE.with_name("suite-v2.json"))
                cases = [s for s in self.suite["samples"] if s["id"] in selection["samples"]]
                content = json.dumps(cases, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                self.suite.update(
                    name="Reference songs / " + ", ".join(s["id"] for s in cases),
                    samples=cases,
                    sha256=hashlib.sha256(content.encode()).hexdigest(),
                )
        self.device = detect(self.args)
        self.probe = MemoryProbe(self.device)
        self.rows = matrix(routes(self.args, self.device), self.device, self.args.models)
        if selection:
            chosen = [
                row
                for row in self.rows
                if row["bits"] in selection["bits"]
                and row["mode"] in selection["modes"]
                and row["concurrency"] in selection["concurrency"]
            ]
            self.rows = [dict(row, index=index) for index, row in enumerate(chosen)]
        elif not self.args.full:
            # Select the lightest installed precision; only one group generates audio.
            candidates = [r for r in self.rows if r["mode"] == "stream" and r["concurrency"] == 1]
            selected = candidates[0]
            for row in candidates:
                try:
                    configuration(self.args, self.device, row["backend"], row["bits"])
                except Unavailable:
                    continue
                selected = row
                break
            self.rows = [dict(selected, index=0)]
        self.send(
            "plan",
            dict(
                profile_mode="custom" if selection else ("full" if self.args.full else "quick"),
                selection=selection,
                device=self.device,
                suite=self.suite,
                recipe=validate_options(dict(RECIPE, caption="profile", seed=0)),
                rows=self.rows,
            ),
        )
        for _, configs in groupby(self.rows, lambda r: (r["backend"], r["bits"])):
            rows = list(configs)
            if self.cancel.marker.exists():
                break
            try:
                self.measure_precision(directory, rows)
            except Unavailable as error:
                for row in rows:
                    if row["status"] == "pending":
                        self.update(row, status="unavailable", reason=str(error))
            except Exception as error:
                # Keep completed cells when a later cell fails unexpectedly.
                for row in rows:
                    if row["status"] in ("pending", "running"):
                        self.update(row, status="error", reason=str(error))
        stopped = self.cancel.marker.exists()
        if stopped:
            for row in self.rows:
                if row["status"] in ("pending", "running"):
                    self.update(row, status="skipped", skip_kind="user_stop", reason="Stopped by user")
        if stopped:
            status = "stopped"
        elif any(r["status"] in ("ok", "oom") or r.get("summary", {}).get("succeeded") for r in self.rows):
            status = "complete"
        elif any(r["status"] == "error" for r in self.rows):
            status = "failed"
        else:
            status = "unavailable"
        return {"status": status, "recommendations": recommendations(self.rows)}

    def measure_precision(self, directory, rows):
        eligible = []
        for row in rows:
            if reason := skip_reason(row, self.ooms):
                self.update(row, status="skipped", reason=reason)
            else:
                eligible.append(row)
        if not eligible:
            return
        first = eligible[0]
        config, env, details = configuration(self.args, self.device, first["backend"], first["bits"])
        with worker_environment(env), scratch(directory) as folder:
            root = Path(folder)
            logs = root / "logs"
            commands = (
                json.loads(config.commands.read_text(encoding="utf-8")) if config.commands else worker_commands(config)
            )
            self.progress(first, "load")
            # Use the same per-worker load/warmup events consumed by service start.
            startup = dict(
                models_root=str(self.args.models), hardware=detect_hardware(), readiness="loading", models=[], warmup={}
            )
            startup_lock = Lock()

            def on_load(event):
                with startup_lock:
                    if event["event"] == "model_warmup":
                        startup["readiness"] = "warming"
                        startup["warmup"][event["component"]] = event
                    else:
                        models = startup["models"]
                        key = (event["name"], event["backend"], event["path"])
                        for i, previous in enumerate(models):
                            if (previous["name"], previous["backend"], previous["path"]) == key:
                                models[i] = event
                                break
                        else:
                            models.append(event)
                    self.send(
                        "progress",
                        dict(
                            index=first["index"],
                            phase="warmup" if startup["readiness"] == "warming" else "load",
                            startup=startup,
                            elapsed=perf_counter() - started,
                        ),
                    )

            # Capture the idle device before constructing the pipeline starts any model.
            baseline = self.probe.gpu_mib()
            started = perf_counter()
            pipeline = MeasuredPipeline(commands, logs, on_load=on_load, quiet=True)
            stage = "lm_load"
            try:
                with Sampler(self.probe, pipeline, baseline) as loading:
                    pipeline.workers["lm"].wait_ready()
                    stage = "audio_load"
                    for name in ("dit", "decoder"):
                        pipeline.workers[name].wait_ready()
                    details.update(
                        load_seconds=perf_counter() - started,
                        max_batch=pipeline.max_batch,
                        lm=pipeline.workers["lm"].ready,
                        audio=pipeline.workers["dit"].ready,
                    )
                    if self.cancel.marker.exists():
                        return
                    stage = "warmup"
                    self.progress(first, "warmup")
                    warmup = {**RECIPE, "caption": "Solo piano instrumental", "duration": 8, "seed": 831001}
                    options = validate_options(warmup)
                    options["profile_timing"] = True
                    warm = Sample(root, options, "warmup")
                    self.cancel.sessions([warm])
                    pipeline.warmup = True
                    try:
                        pipeline.run(warm)
                    finally:
                        pipeline.warmup = False
                    self.cancel.sessions([])
                    details["warmup_seconds"] = perf_counter() - warm.started
                details["load_memory"] = loading.report()
                if self.cancel.marker.exists():
                    return
                if warm.status != "complete" or not warm.timeline.committed:
                    event = next((e for e in warm.events if e["event"] == "error"), {})
                    stage = event.get("stage", "warmup")
                    if stage == "ar":
                        stage = "warmup_ar"
                    raise RuntimeError(event.get("message") or "Warmup produced no audio")
                startup.update(readiness="ready", seconds=perf_counter() - started)
                details["startup"] = startup
                for row in eligible:
                    if self.cancel.marker.exists():
                        break
                    if reason := skip_reason(row, self.ooms):
                        self.update(row, status="skipped", reason=reason)
                    elif row["concurrency"] > pipeline.max_batch:
                        self.update(
                            row,
                            status="unsupported",
                            reason=f"Worker supports AR concurrency ≤ {pipeline.max_batch}",
                        )
                    else:
                        self.update(row, status="running", configuration=details)
                        try:
                            self.measure_row(row, pipeline, root)
                        except Exception as error:
                            # A failure writing one group's results or audio is local to that group.
                            self.update(row, **failure("measurement", str(error), type(error).__name__))
            except Exception as error:
                details["load_memory"] = loading.report()
                failed = next((r for r in eligible if r["status"] in ("running", "pending")), first)
                problem = failure(stage, str(error), type(error).__name__, diagnostics(logs, stage, {}))
                self.update(failed, **problem, configuration=details, memory=loading.report())
                if problem["status"] == "oom":
                    self.ooms.append((failed, stage))
                for row in eligible:
                    if row["status"] == "pending":
                        self.update(
                            row,
                            status="skipped",
                            reason=f"Configuration failed in group {failed['index'] + 1} ({stage})",
                        )
            finally:
                self.cancel.sessions([])
                pipeline.close()

    @contextmanager
    def live_group(self, row, sessions, origin, sampler):
        """Send transient readings without blocking the model's token and audio threads."""
        finished = Event()
        ids = [s.id for s in sessions]

        def publish():
            while not finished.wait(0.35):
                self.send(
                    "progress",
                    dict(
                        index=row["index"],
                        phase="generate",
                        sample_ids=ids,
                        live_samples=[s.live_sample(origin) for s in sessions],
                        memory={**sampler.readings(), "latest": sampler.latest},
                    ),
                )

        self.progress(row, "generate", ids)
        watcher = Thread(target=publish, daemon=True)
        watcher.start()
        try:
            yield
        finally:
            finished.set()
            watcher.join()

    def measure_row(self, row, pipeline, root):
        inputs = self.suite["samples"]
        concurrency = row["concurrency"]
        results, groups, recordings = [], [], []
        with TemporaryDirectory(dir=root) as folder:
            startup = row["configuration"]["load_memory"]
            with Sampler(
                self.probe, pipeline, startup["baseline_device_used_mib"], startup["peak_device_used_mib"]
            ) as sampler:
                origin = perf_counter()
                for offset in range(0, len(inputs), concurrency):
                    if self.cancel.marker.exists():
                        break
                    sessions = []
                    for case in inputs[offset : offset + concurrency]:
                        options = validate_options(
                            {
                                **RECIPE,
                                **case,
                                "streaming": row["mode"] == "stream",
                                "concurrency": concurrency,
                            }
                        )
                        options["profile_timing"] = True
                        sessions.append(Sample(Path(folder), options, case["id"]))
                    offsets = log_positions(pipeline.logs)
                    self.cancel.sessions(sessions)
                    try:
                        with self.live_group(row, sessions, origin, sampler):
                            if len(sessions) == 1:
                                pipeline.run(sessions[0])
                            else:
                                pipeline.run_group(sessions)
                    except Exception as error:
                        # Group submission can fail before the per-song readers have started.
                        for session in sessions:
                            session.emit("error", stage="ar", message=str(error), error_type=type(error).__name__)
                            session.status = "failed"
                    finally:
                        self.cancel.sessions([])
                    groups.append(len(sessions))
                    for session in sessions:
                        item = session.result(origin)
                        if item["status"] == "error":
                            item.update(
                                failure(
                                    item["stage"],
                                    item["reason"],
                                    diagnostics=diagnostics(pipeline.logs, item["stage"], offsets),
                                )
                            )
                        results.append(item)
                        if item["status"] == "ok":
                            recordings.append((item, session.pcm))
                    self.update(row, samples=results.copy(), groups=groups.copy(), memory=sampler.readings())
                    if any(s["status"] == "oom" and s["stage"] == "ar" for s in results):
                        self.ooms.append((row, "ar"))
                        break
                elapsed = perf_counter() - origin
            # Keep exports outside the measured generation clock and resource sample.
            if recordings:
                self.progress(row, "export")
            for item, path in recordings:
                if self.cancel.marker.exists():
                    break
                started = perf_counter()
                try:
                    write_audio(committed_pcm(path), path.with_suffix(".flac"), "flac")
                except Exception as error:
                    item.update(failure("export", str(error), type(error).__name__))
                item["export_seconds"] = perf_counter() - started
        summary = summarize(results, elapsed)
        baseline = next(
            (
                r
                for r in self.rows
                if r["backend"] == row["backend"]
                and r["bits"] == row["bits"]
                and r["mode"] == row["mode"]
                and r["concurrency"] == 1
                and r["status"] == "ok"
            ),
            None,
        )
        problem = next((s for s in results if s["status"] == "oom"), None)
        if not problem:
            problem = next((s for s in results if s["status"] not in ("ok", "paused")), None)
        if self.cancel.marker.exists():
            status = "stopped"
        elif problem:
            status = problem["status"]
        else:
            status = "ok" if summary["succeeded"] == len(inputs) else "error"
        if status == "ok" and baseline:
            base_time = baseline["summary"]["ar_batch_seconds"]
            if base_time and summary["ar_batch_seconds"]:
                summary["ar_speedup"] = base_time / summary["ar_batch_seconds"]
            base_rate = baseline["summary"]["ar_batch_tok_s"]
            if base_rate and summary["ar_batch_tok_s"]:
                summary["ar_throughput_speedup"] = summary["ar_batch_tok_s"] / base_rate
        memory = sampler.report()
        memory["by_stage"] = sampler.phase_peaks(results, origin)
        self.update(
            row,
            status=status,
            reason=(problem or {}).get("reason"),
            samples=results,
            summary=summary,
            memory=memory,
            groups=groups,
        )
