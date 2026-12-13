"""Local model executor for the Rust service (version 1 JSON Lines protocol).

This module has no HTTP routes, business queue, public job state or library writes.
Rust assigns IDs and execution attempts. Python owns model parameters and computation
files and reports facts only after the corresponding write has completed.
"""

import argparse
from copy import copy
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import signal
import subprocess
import time
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from time import perf_counter

import numpy as np

from .backend import add_model_arguments, worker_commands
from .host.encoding import child_environment, utf8_streams
from .host.logging_setup import configure, get_logger
from .options import SAMPLING_DEFAULTS, validate_options
from .pipeline import Pipeline
from .process import NO_WINDOW
from .session import Session
from .timeline import CONTEXT, FRAME_RATE, HOP, SAMPLES_PER_FRAME, WINDOW_FRAMES

log = get_logger("engine")

PROTOCOL = 1
MAX_MESSAGE = 4 * 1024 * 1024


class Computation(Session):
    """Pipeline-compatible computation state; public state and events belong to Rust.

    ``status`` is the existing Pipeline's local return value. It is never persisted
    or published as a job status. A finished fact follows the durable checkpoint.
    """

    def __init__(self, root, options, key, attempt, publish):
        super().__init__(root, options, key)
        self.attempt = attempt
        self.publish = publish
        self.engine_seq = 0
        self.branch_spec = None
        self.finished = False
        self.checkpoint = self.directory / f"compute-{attempt}.npz"

    def fact(self, kind, **fields):
        with self.lock:
            self.engine_seq += 1
            self.publish(
                dict(
                    version=PROTOCOL,
                    kind=kind,
                    job=self.id,
                    attempt=self.attempt,
                    sequence=self.engine_seq,
                    elapsed=perf_counter() - self.started,
                    **fields,
                )
            )

    def emit(self, event, **fields):
        with self.lock:
            if event == "status":
                if fields.get("status") == "running":
                    self.fact("started", seed=fields.get("seed"))
                return
            # Only score events are needed by fork_score; do not retain an unbounded log.
            if event == "abc":
                self.events = [dict(event=event, **fields)]
            self.fact(
                "progress",
                data=dict(event=event, elapsed=perf_counter() - self.started, **fields),
            )

    def save(self):
        with self.lock:
            temporary = self.checkpoint.with_suffix(".tmp.npz")
            metadata = dict(
                version=1,
                id=self.id,
                attempt=self.attempt,
                options=self.options,
                state=self.state,
                committed=self.timeline.committed,
                retake=self.timeline.retake,
                first_pcm=self.first_pcm,
            )
            np.savez(
                temporary,
                metadata=json.dumps(metadata, ensure_ascii=False),
                latent=self.timeline.latent,
                pending=self.timeline.pending,
                first_packet_latent=self.timeline.first_packet_latent,
            )
            # Flush before advertising a recovery point. Rust commits the reference separately.
            # Opened for update: Windows flushes a file only through a handle that may write.
            with self.pcm.open("r+b") as audio:
                os.fsync(audio.fileno())
            with temporary.open("r+b") as stream:
                os.fsync(stream.fileno())
            temporary.replace(self.checkpoint)
            self.fact(
                "checkpoint",
                file=self.checkpoint.name,
                samples=self.timeline.committed,
                status=self.status,
            )
            if self.status in ("paused", "complete", "failed") and not self.finished:
                # A member can pause while the rest of its assigned group is still computing.
                self.fact("finished", outcome=self.status)
                self.finished = True

    def load(self, filename, legacy_abc=None):
        if Path(filename).name != filename:
            raise ValueError("Invalid checkpoint name")
        if filename == "state.npz" and legacy_abc is None:
            # Reuse the original validation, including first-window latent shape and PCM length.
            restored = Session.restore(self.directory.parent, self.id)
            self.state = restored.state
            self.timeline = restored.timeline
            self.events = [event for event in restored.events if event["event"] == "abc"][-1:]
            self.first_pcm = restored.first_pcm
            self.started = restored.started
            return
        # An interrupted ABC stage may only have published its score in events.
        # ComfyUI indexes these for both native and imported checkpoints.
        if legacy_abc:
            self.events = [dict(event="abc",text=legacy_abc)]
        with np.load(self.directory / filename, allow_pickle=False) as saved:
            metadata = json.loads(saved["metadata"].item())
            if metadata["id"] != self.id:
                raise ValueError("Checkpoint ID does not match session")
            self.state = metadata["state"]
            self.timeline.latent = saved["latent"]
            self.timeline.pending = saved["pending"]
            if "first_packet_latent" in saved:
                self.timeline.first_packet_latent = saved["first_packet_latent"]
            elif metadata["committed"] and not len(self.timeline.latent) and not self.options.get("upload"):
                self.timeline.first_packet_latent = np.load(self.directory / "window.npy", allow_pickle=False)
            self.timeline.committed = metadata["committed"]
            self.timeline.retake = metadata.get("retake", False)
            if metadata["committed"] and not len(self.timeline.latent) and not self.options.get("upload"):
                prefix = self.timeline.first_packet_latent
                frames = metadata["committed"] // SAMPLES_PER_FRAME
                if prefix.ndim != 2 or prefix.shape[1] != 128 or len(prefix) < frames:
                    raise ValueError("stored first-packet latent does not cover the published audio")
                self.timeline.first_packet_latent = prefix[:frames].copy()
        expected = self.timeline.committed * 8
        if self.pcm.stat().st_size != expected:
            # Session.restore reports inconsistent files; migration must not silently trim audio.
            raise ValueError("stored PCM length does not match the saved cursor")
        # A new Retake has retained audio but has not emitted its first newly computed PCM.
        # Preserve that distinction when Rust hands its checkpoint to a new assignment.
        self.first_pcm = metadata.get("first_pcm", self.timeline.committed > 0)

    def new_branch(self, root, options):
        if self.branch_spec is None:
            raise ValueError("Rust must allocate a retake ID and attempt")
        key, attempt = self.branch_spec
        return Computation(root, options, key, attempt, self.publish)


class Executor:
    def __init__(self, args, publish):
        self.args, self.publish = args, publish
        # worker_commands resolves defaults in-place. Preserve the explicit launch options
        # when probing another backend, whose default drafter and device may differ.
        self.launch_args = copy(args)
        self.profile_cancel = None
        self.shutting_down = Event()
        self.root = args.out.resolve() / "versions"
        self.root.mkdir(parents=True, exist_ok=True)
        self.pipeline = None
        self.executions = {}  # Currently assigned computations, never pending jobs.
        self.thread = None
        self.lock = Lock()
        self.media_lock = Lock()
        self.warmup_started = perf_counter()
        self.warmup_finished = None
        self.info = {
            "readiness": "warming",
            "sampling_defaults": SAMPLING_DEFAULTS,
            "max_batch": 1,
            "mode": "live",
            "playback_gain": 1.0,
            "output_target_lufs": -16.0,
            "flash_precision": None,
            "lm_backend": None,
            "audio_backend": None,
            "audio_device": None,
            "can_initialize": False,
            "dit_window_frames": WINDOW_FRAMES if args.fixed_window else None,
        }

    def report_hardware(self):
        """Publish best-effort device facts independently from model readiness."""
        from .host.hardware import detect

        self.publish(dict(version=PROTOCOL, kind="hardware", data=detect()))

    def report_load(self, event):
        """Forward loader measurements; the service owns their public snapshot."""
        self.publish(dict(version=PROTOCOL, kind=event["event"], data=event))

    def bootstrap(self):
        warm = None
        # Detect hardware alongside loading; slow system tools must not delay inference.
        Thread(target=self.report_hardware, daemon=True).start()
        log.info("loading the models for the service")
        try:
            commands = (
                json.loads(self.args.commands.read_text(encoding="utf-8"))
                if self.args.commands
                else worker_commands(self.args)
            )
            self.pipeline = Pipeline(
                commands, self.root.parent / "logs", staged=self.args.staged, on_load=self.report_load, quiet=True
            )
            # ComfyUI modification. On-demand nodes may load without rendering a hidden
            # 51.2 s song. Never publish "ready" before all resident workers acknowledge.
            if os.getenv("AMF_LOAD_ONLY") == "1":
                for worker in dict.fromkeys(self.pipeline.workers.values()):
                    worker.wait_ready()
                self.refresh_info()
                self.info["readiness"] = "ready"
                return
            self.pipeline.warmup = True
            preset = json.loads((Path(__file__).parent / "data" / "warmup.json").read_text())
            frames = WINDOW_FRAMES + HOP if self.args.fixed_window else WINDOW_FRAMES
            options = validate_options(
                dict(
                    preset,
                    abc=False,
                    music=True,
                    seed=831001,
                    duration=frames / FRAME_RATE,
                    fixed_window=self.args.fixed_window,
                )
            )
            with TemporaryDirectory(prefix="warmup-", dir=self.root.parent) as folder:
                # Private warmup has no service job, and its files disappear on completion.
                warm = Session(Path(folder), options)
                self.executions = {warm.id: warm}
                self.pipeline.run(warm)
                self.check_warmup(warm)
            self.refresh_info()
            self.info["readiness"] = "ready"
            log.success(
                "models ready: {} language model on {} audio",
                self.info.get("lm_backend"),
                self.info.get("audio_backend"),
            )
        except Exception as error:
            log.opt(exception=error).error("model warm-up failed: {}", error)
            # ComfyUI shows the worker's cause on the loading node as well as in the log.
            self.info["error"] = str(error) or type(error).__name__
            self.info["readiness"] = "failed"
        finally:
            if self.pipeline is not None:
                self.pipeline.warmup = False
            self.executions = {}
            self.warmup_finished = perf_counter()
            self.publish(dict(version=PROTOCOL, kind="capabilities", data=self.capabilities()))
            if warm is not None:
                self.publish(
                    dict(
                        version=PROTOCOL,
                        kind="warmup_metrics",
                        data={
                            "readiness": self.info["readiness"],
                            "seconds": self.warmup_finished - self.warmup_started,
                            "seed": warm.options["seed"],
                            "fixed_window": self.args.fixed_window,
                            "stages": [
                                event
                                for event in warm.events
                                if event["event"]
                                in (
                                    "dit_condition",
                                    "dit",
                                    "decoder",
                                    "first_pcm",
                                    "error",
                                )
                            ],
                        },
                    )
                )

    def check_warmup(self, session):
        """The models are ready only after the warm-up song produced both expected windows."""
        expected = (
            [(0, WINDOW_FRAMES), (HOP, HOP + WINDOW_FRAMES)]
            if self.args.fixed_window
            else [(0, CONTEXT), (0, WINDOW_FRAMES)]
        )
        actual = [(event["start"], event["end"]) for event in session.events if event["event"] == "decoder"]
        same = (
            len(actual) == len(expected)
            and actual[:-1] == expected[:-1]
            and actual[-1][0] == expected[-1][0]
            and actual[-1][0] < actual[-1][1] <= expected[-1][1]
        )
        if session.status != "complete" or not same:
            detail = next(
                (event["message"] for event in session.events if event["event"] == "error"),
                actual,
            )
            raise RuntimeError(f"warmup {session.status}, expected {expected}, got {detail}")

    def capabilities(self):
        """Read current worker metadata without owning HTTP or service task state."""
        if self.pipeline is not None:
            try:
                self.refresh_info()
            except (FileNotFoundError, KeyError, ValueError):
                # The HTTP service, including hardware profiling, remains reachable when
                # normal warmup is about to report a missing or invalid local model.
                if self.info["readiness"] not in ("warming", "failed"):
                    raise
        end = self.warmup_finished or perf_counter()
        return {**self.info, "warmup_seconds": round(end - self.warmup_started, 1)}

    def refresh_info(self):
        lm = self.pipeline.workers.get("lm")
        audio = self.pipeline.workers.get("dit")
        ready = (lm.ready if lm else None) or {}
        ar = (audio.ready if audio else None) or {}
        precision = ready.get("weight_precision")
        if lm is None and self.pipeline.staged and self.pipeline.can_initialize:
            # The LM exits during the audio stage. Its selected precision still applies.
            bits = self.args.bits or 4
            precision = "BF16" if bits == 16 else f"{bits}-bit"
        if ready.get("loop_depth") is not None:
            self.info["loop_depth"] = ready["loop_depth"]
        self.info.update(
            flash_precision=precision,
            lm_backend=ready.get("backend"),
            audio_backend=ar.get("backend"),
            audio_device=ar.get("device"),
            max_batch=self.pipeline.max_batch,
            can_initialize=self.pipeline.can_initialize,
        )
        if not self.args.commands:
            dit = json.loads((self.args.dit / "config.json").read_text())
            self.info.update(dit_patch_size=dit["patch_size"])

    def normalize(self, values):
        normalized = validate_options({**values, "fixed_window": self.args.fixed_window})
        # Custom workers can supply the depth they actually loaded in the ready message.
        depth = self.info.get("loop_depth")
        if depth is None and not self.args.commands:
            from .lm.loop_config import loop_depth

            depth = loop_depth()
        revision = {"precision": self.info.get("flash_precision")}
        if depth is not None:
            normalized["loop_depth"] = revision["loop_depth"] = depth
        if self.info.get("flash_precision"):
            normalized["flash_precision"] = self.info["flash_precision"]
        # This mirrors Pipeline.run_group's compatibility contract in one model-owned place.
        compatible = json.dumps(
            [
                normalized["sampling"],
                normalized["concurrency"],
                normalized.get("flash_precision"),
            ],
            sort_keys=True,
        )
        return dict(
            options=normalized,
            batch_count=int(values.get("batch") or 1),
            schema=1,
            model_revision=revision,
            group_key=hashlib.sha256(compatible.encode()).hexdigest(),
            capacity=min(normalized["concurrency"], self.info["max_batch"]),
        )

    def computation(self, spec):
        session = Computation(self.root, spec["options"], spec["id"], spec["attempt"], self.publish)
        session.started -= spec.get("elapsed", 0.0)
        if spec.get("checkpoint"):
            session.load(spec["checkpoint"],spec.get("legacy_abc"))
        return session

    def execute(self, sessions):
        log.info(
            "assignment: {} song(s), seeds {}", len(sessions), [session.options.get("seed") for session in sessions]
        )
        try:
            if len(sessions) > 1:
                self.pipeline.run_group(sessions)
            else:
                self.pipeline.run(sessions[0])
        except Exception as error:
            log.opt(exception=error).error("assignment failed: {}", error)
            for session in sessions:
                session.status = "failed"
                session.fact("progress", data={"event": "error", "message": str(error)})
        finally:
            with self.lock:
                self.executions = {}
            for session in sessions:
                if not session.finished:
                    session.fact("finished", outcome=session.status)
                    session.finished = True
            # The whole batch has drained, including model reader threads.
            self.publish(dict(version=PROTOCOL, kind="idle"))

    def handle(self, op, data):
        """Dispatch local model operations; HTTP and job admission remain in Rust."""
        if op == "hello":
            return {"protocol": PROTOCOL, "info": self.capabilities()}
        if op == "normalize":
            return self.normalize(data)
        if op == "normalize_next":
            normalized = self.normalize(data["input"])
            # Later batch items with the first item's seed get seed + index (Python integers, unbounded).
            if normalized["options"]["seed"] == data["first_seed"]:
                normalized["options"]["seed"] += data["index"]
            return normalized
        if op == "start":
            return self.start_assignment(data)
        if op == "cancel":
            return self.cancel_assignment(data)
        if op == "import":
            return self.legacy_metadata(data)
        if op == "validate":
            # Restore on first access; a malformed PCM file or latent is reported as an error.
            try:
                if data.get("checkpoint"):
                    self.computation(data)
                elif data["options"].get("upload"):
                    if (self.root / data["id"] / "audio.f32").stat().st_size != data["samples"] * 8:
                        raise ValueError("stored PCM length does not match the saved cursor")
                else:
                    return {"missing": True}
            except FileNotFoundError:
                return {"missing": True}
            return {"missing": False}
        if op == "retake":
            return self.retake(data)
        if op == "initialize":
            return self.initialize(data)
        if op in ("profile_options", "profile_validate"):
            from .profile.selection import catalog, validate

            options = catalog(self.launch_args)
            return options if op == "profile_options" else validate(data, options)
        if op == "profile":
            return self.measure_profile(data["id"], data.get("full", False), data.get("selection"))
        if op == "wake":
            if self.info["readiness"] == "cold":
                self.info["readiness"] = "warming"
                self.warmup_started = perf_counter()
                self.thread = Thread(target=self.bootstrap)
                self.thread.start()
            return {"accepted": True}
        with self.media_lock:
            return self.media(op, data)

    def start_assignment(self, data):
        """Run only the group assigned by Rust; this adapter has no pending queue."""
        with self.lock:
            if self.executions:
                raise ValueError("Executor already has an assignment")
            if self.info["readiness"] != "ready":
                raise ValueError("Models are not ready")
            log.info("starting an assignment of {} song(s)", len(data["jobs"]))
            sessions = [self.computation(spec) for spec in data["jobs"]]
            for session, spec in zip(sessions, data["jobs"]):
                session.cancelled.clear()
                if spec.get("cancel"):
                    session.cancelled.set()
            self.executions = {s.id: s for s in sessions}
            self.thread = Thread(target=self.execute, args=(sessions,))
            self.thread.start()
        return {"accepted": True}

    def cancel_assignment(self, data):
        """Cancel the matching execution attempt without touching a later resume."""
        with self.lock:
            session = self.executions.get(data["id"])
            if session and session.attempt == data["attempt"]:
                session.request_cancel()
        return {"accepted": True}

    def legacy_metadata(self, data):
        """Read the headers of songs saved before session.json existed; Rust imports their service metadata."""
        records = []
        paths = sorted(path for path in self.root.glob("*/state.npz") if path.parent.name > data.get("after", ""))
        for path in paths[:32]:
            try:
                header = Session.saved_metadata(path)
                records.append({**header, "state": None, "updated": path.stat().st_mtime})
            except (ValueError, OSError, KeyError):
                continue
        return {
            "records": records,
            "next": paths[31].parent.name if len(paths) > 32 else None,
        }

    def retake(self, data):
        """Use Session.fork/fork_score unchanged, with the branch ID allocated by Rust."""
        # Session.fork takes the live computation lock before copying its cursor/audio.
        # Rust cancels the source only after this snapshot succeeds.
        with self.lock:
            source = self.executions.get(data["source"]["id"])
        if source is None:
            source = self.computation(data["source"])
        source.branch_spec = (data["id"], data["attempt"])
        if "abc_prefix" in data:
            branch = source.fork_score(self.root, data["seed"], str(data["abc_prefix"]))
            if "music" in data:
                branch.options["music"] = bool(data["music"])
                branch.save()
        else:
            branch = source.fork(self.root, data["seed"], float(data["seconds"]))
        return {
            "options": branch.options,
            "checkpoint": branch.checkpoint.name,
            "samples": branch.timeline.committed,
        }

    def initialize(self, data):
        """Apply the selected MLX precision and restore the previous models on failure."""
        if self.executions:
            raise ValueError("Pause or stop the current generation first")
        bits = data["weight_bits"]
        if type(bits) is not int or bits not in (4, 8, 16):
            raise ValueError("Choose BF16, 8-bit or 4-bit")
        if not self.pipeline.can_initialize:
            raise ValueError("This service cannot change the model precision")
        log.info("applying {}-bit MLX model weights", bits)
        previous = self.pipeline.workers.pop("lm", None)
        self.warmup_started = perf_counter()
        self.warmup_finished = None
        previous_bits = self.args.bits or 4
        if previous is not None:
            precision = (previous.ready or {}).get("weight_precision")
            if precision:
                previous_bits = 16 if precision == "BF16" else int(precision.split("-")[0])
            previous.close()
        try:
            try:
                self.pipeline.workers["lm"] = self.warm_lm(bits)
                self.args.bits = bits
            except Exception as error:
                log.opt(exception=error).error(
                    "MLX model reload failed at {}-bit weights: {}; restoring {}-bit weights",
                    bits,
                    error,
                    previous_bits,
                )
                self.pipeline.workers["lm"] = self.warm_lm(previous_bits)
            self.refresh_info()
            self.info["readiness"] = "ready"
        except Exception:
            self.info["readiness"] = "failed"
            raise
        finally:
            self.warmup_finished = perf_counter()
            self.publish(dict(version=PROTOCOL, kind="capabilities", data=self.capabilities()))
        return self.info

    def warm_lm(self, bits):
        """Exercise the replacement LM before returning it to Rust's scheduler."""
        worker = self.pipeline.open_lm(bits)
        try:
            preset = json.loads((Path(__file__).parent / "data" / "warmup.json").read_text())
            options = validate_options(dict(preset, abc=False, music=True, seed=831001, duration=1.28))
            with TemporaryDirectory(prefix="lm-warmup-", dir=self.root.parent) as folder:
                worker.send(dict(options=options, state=None, cancel=str(Path(folder) / "cancel")))
                while True:
                    reply = worker.read()
                    if reply.get("event") == "error":
                        raise RuntimeError(reply.get("message", "LM warmup failed"))
                    if reply.get("event") == "result":
                        if reply.get("status") != "complete":
                            raise RuntimeError("LM warmup did not finish")
                        return worker
        except Exception:
            worker.close()
            raise

    def measure_profile(self, run_id, full=False, selection=None):
        """Lend an idle device to the isolated measurement process, then restore its models."""
        if self.thread:
            self.thread.join()
        folder = self.root.parent / "profiles" / run_id
        marker = folder / "cancel"
        self.profile_cancel = marker
        restore = self.info["readiness"] == "ready"
        previous = self.info.copy()
        if self.pipeline:
            self.pipeline.close()
            self.pipeline = None
        command = [sys.executable, "-m", "acemusic.profile", "--cancel", str(marker)]
        if selection:
            command.extend(["--selection", json.dumps(selection)])
        if full:
            command.append("--full")
        for name in (
            "models",
            "target",
            "drafter",
            "dit",
            "decoder",
            "backend",
            "audio_device",
            "ar_python",
            "audio_python",
            "kv_cache_memory_bytes",
            "gpu_memory_utilization",
            "commands",
        ):
            value = getattr(self.launch_args, name)
            if value is not None:
                command.extend(["--" + name.replace("_", "-"), str(value)])
        result = None
        try:
            with subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                env=child_environment(),
                creationflags=NO_WINDOW,
            ) as child:
                for line in child.stdout:
                    packet = json.loads(line)
                    if packet["event"] == "result":
                        result = packet["data"]
                    else:
                        self.publish(dict(version=PROTOCOL, kind="profile", id=run_id, **packet))
                if child.wait() != 0 or result is None:
                    raise RuntimeError("Benchmark process exited before finishing; check the service log")
        finally:
            self.profile_cancel = None
            if restore and not self.shutting_down.is_set():
                self.publish(
                    dict(version=PROTOCOL, kind="profile", id=run_id, event="progress", data={"phase": "restore"})
                )
                # The user may have changed the resident MLX precision since service startup.
                if previous.get("lm_backend") == "mlx":
                    bits = {"4-bit": 4, "8-bit": 8, "BF16": 16}.get(previous["flash_precision"])
                    if bits is not None:
                        self.args.bits = bits
                self.info["readiness"] = "warming"
                self.warmup_started = perf_counter()
                self.warmup_finished = None
                self.bootstrap()
        if restore and self.info["readiness"] != "ready":
            result["restore_error"] = "Could not restore the resident models; check the service log"
        return result

    def media(self, op, data):
        # These are computations over Rust-selected files, with no library/settings writes.
        from .audio_output import (
            committed_pcm,
            processed_range,
            track_gain,
            write_audio,
        )
        from .cover.library import SheetSage2, decode_audio, read_tags, environment_python
        from .artwork import cover_pixels, png

        if op == "cover_check":
            folder = Path(data["folder"]).expanduser().resolve()
            result = {"folder": str(folder), "python": str(environment_python(folder))}
            try:
                report = SheetSage2().run(folder, "--check")
                result.update(report, ready=bool(report.get("ok")))
                if not result["ready"]:
                    result["error"] = "Missing " + ", ".join(report.get("missing", []))
            except (ValueError, RuntimeError, OSError) as error:
                result.update(ready=False, error=str(error))
            return result
        directory = self.root / data["id"]
        if op == "upload":
            content = (directory / "upload").read_bytes()
            audio = decode_audio(content)
            tags = read_tags(content)
            options = validate_options({"caption": tags["title"] or data["name"]})
            options.update(
                upload=data["name"],
                caption=tags["caption"][:4096],
                lyrics=tags["lyrics"][: 4096 - len(tags["caption"][:4096])],
            )
            audio.astype("<f4").tofile(directory / "audio.f32")
            return {
                "options": options,
                "samples": len(audio),
                "title": tags["title"] or Path(data["name"]).stem,
            }
        recording = directory / "audio.f32"
        audio = (
            committed_pcm(recording)[: data.get("samples", 0)] if recording.exists() else np.empty((0, 2), dtype="<f4")
        )
        if op == "export":
            path = directory / data["file"]
            write_audio(audio, path, data["format"])
            return {"file": path.name}
        if op == "pcm":
            start, end = data["start"], data["end"]
            path = directory / data["file"]
            # ComfyUI modification. Bound 4x oversampling memory for 10-minute masters.
            # Each processed_range includes the original filter tails.
            from .audio_output import BLOCK
            gain = track_gain(audio) if data["track"] else None
            with path.open("wb") as dest:
                for pos in range(start, end, BLOCK):
                    limit = min(end, pos + BLOCK)
                    samples = processed_range(audio, pos, limit, gain) if gain is not None else audio[pos:limit]
                    samples.astype("<f4", copy=False).tofile(dest)
            return {"file": path.name}
        if op == "cover":
            path = directory / data["file"]
            path.write_bytes(png(cover_pixels(data.get("seed"), audio)))
            return {"file": path.name}
        if op == "score":
            if data.get("checkpoint"):
                header = Session.saved_metadata(directory / data["checkpoint"])
                own = (header.get("state") or {}).get("abc")
                if own:
                    return {
                        "abc": own.strip(),
                        "source": "song",
                        "seconds": len(audio) / 48000,
                    }
            folder = self.root.parent / "cover-sources" / data["id"]
            folder.mkdir(parents=True, exist_ok=True)
            source = folder / "song.flac"
            write_audio(audio, source, "flac")
            result = SheetSage2().run(
                Path(data["folder"]),
                "--audio",
                str(source),
                "--out",
                str(folder / "sheetsage2"),
            )
            if result.get("abc_error") or not result.get("abc"):
                raise ValueError(f"SheetSage2 wrote no score: {result.get('abc_error') or 'no ABC'}")
            return {
                "abc": result["abc"].strip(),
                "source": "sheetsage2",
                # ComfyUI modification. Keep timing and any transcription/grid warnings.
                "warnings": result.get("warnings", []),
                "load_seconds": result.get("load_seconds", 0),
                "seconds": len(audio) / 48000,
                "transcribe_seconds": result["transcribe_seconds"],
            }
        raise ValueError(f"Unknown engine operation: {op}")

    def close(self):
        with self.lock:
            for session in self.executions.values():
                session.request_cancel()
        if self.thread:
            self.thread.join()
        if self.pipeline:
            self.pipeline.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--commands", type=Path)
    parser.add_argument("--fixed-window", action="store_true")
    args = parser.parse_args()
    # The service reads this protocol as UTF-8 on every platform, and its log keeps the
    # diagnostics of any script a caption or a model message can contain.
    utf8_streams()
    # Diagnostics go to stderr, which the service keeps in its log; stdout is the protocol.
    configure("engine")
    output, sys.stdout = sys.stdout, sys.stderr
    requests = sys.stdin.buffer
    if os.name == "nt":
        # Read the supervisor's requests from a private handle and leave the null device as
        # standard input. Windows makes every other query of a pipe wait while one thread
        # reads it, and this thread reads it all the time: the first import of SciPy in a
        # media thread (its runtime looks at standard input) and the start of any child
        # Python that inherited the pipe then waited for the supervisor's next request.
        requests = os.fdopen(os.dup(0), "rb")
        null = os.open(os.devnull, os.O_RDONLY)
        os.dup2(null, 0)
        os.close(null)
    write_lock = Lock()

    def publish(message):
        line = json.dumps(message, ensure_ascii=False, allow_nan=False)
        if len(line.encode()) > MAX_MESSAGE:
            raise ValueError("Engine message exceeds 4 MiB")
        with write_lock:
            output.write(line + "\n")
            output.flush()

    # The OS lock prevents a replacement from loading models before an orphan exits.
    args.out.mkdir(parents=True, exist_ok=True)
    engine_lock = (args.out / "engine.lock").open("a+")
    if os.name == "nt":
        import msvcrt

        engine_lock.seek(0)
        if not engine_lock.read(1):
            engine_lock.write("0")
            engine_lock.flush()
        engine_lock.seek(0)
        msvcrt.locking(engine_lock.fileno(), msvcrt.LK_NBLCK, 1)
        # EOF also covers a supervisor dying before assigning its Windows Job Object.
        acknowledgement = requests.readline(MAX_MESSAGE + 1)
        if json.loads(acknowledgement or b"{}").get("op") != "supervised":
            raise RuntimeError("Rust supervisor exited before executor startup")
    else:
        import fcntl

        fcntl.flock(engine_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    parent = int(os.environ.get("ACEMUSIC_SUPERVISOR_PID", os.getppid()))
    # Not on Windows: a virtual environment's python.exe is a launcher, so this process's
    # parent is that launcher and never the supervisor. The acknowledgement above and the
    # supervisor's Job Object cover the same case there.
    if os.name != "nt" and os.getppid() != parent:
        raise RuntimeError("Rust supervisor exited before executor startup")

    def watch_parent():
        while os.getppid() == parent:
            time.sleep(0.25)
        # Rust owns our dedicated process group. A killed supervisor cannot run cleanup.
        os.killpg(os.getpgrp(), signal.SIGTERM)

    if os.name != "nt":
        Thread(target=watch_parent, daemon=True).start()
    executor = Executor(args, publish)
    if os.environ.get("ACEMUSIC_DEFER_MODELS") == "1":
        executor.info["readiness"] = "cold"
    else:
        executor.thread = Thread(target=executor.bootstrap)
        executor.thread.start()
    # Bound slow media work separately, leaving cancellation input responsive during transcription.
    slow = ThreadPoolExecutor(max_workers=2, thread_name_prefix="media")

    def respond(message):
        try:
            result = executor.handle(message["op"], message.get("data", {}))
            publish(dict(version=PROTOCOL, request=message["request"], result=result))
        except Exception as error:
            publish(
                dict(
                    version=PROTOCOL,
                    request=message["request"],
                    error=str(error),
                    error_type="invalid" if isinstance(error, (ValueError, KeyError, TypeError)) else "execution",
                )
            )

    try:
        while line := requests.readline(MAX_MESSAGE + 1):
            if len(line) > MAX_MESSAGE:
                raise ValueError("Engine request exceeds 4 MiB")
            message = json.loads(line)
            if message.get("version") != PROTOCOL:
                raise ValueError("Incompatible engine protocol")
            if message["op"] == "shutdown":
                break
            if message["op"] in {
                "cover_check",
                "upload",
                "export",
                "pcm",
                "cover",
                "score",
                "initialize",
                "profile",
            }:
                # HTTP admission already bounds outstanding requests. Wait in this pool
                # instead of inventing a new business error when media work is occupied.
                slow.submit(respond, message)
            else:
                respond(message)
    finally:
        executor.shutting_down.set()
        marker = executor.profile_cancel
        if marker is not None:
            marker.touch()
        with executor.lock:
            for computation in executor.executions.values():
                computation.request_cancel()
        slow.shutdown(wait=True)
        executor.close()


if __name__ == "__main__":
    main()
