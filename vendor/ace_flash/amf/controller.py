"""Per-user lifecycle, admission, batching and recovery for the bundled executor."""

from __future__ import annotations

import logging
import math
import re
import threading
from uuid import uuid4

from .assets import Download
from .media import Media
from .profile import Profiles
from .prompts import clean_text, retake_prefix, validate_sampling, validate_score
from .runtime import Executor, capabilities, inactive_options, preflight, resolve
from .store import TERMINAL, Store, encode, key


def bounded_int(name, value, low, high):
    if type(value) not in (float, int, str):
        raise ValueError(f"{name} must be an integer")
    n = float(value)
    if not n.is_integer() or not low <= n <= high:
        raise ValueError(f"{name} must be an integer between {low} and {high}")
    return int(n)


def same_options(left, right, ignored=()):
    # Cache hits must not let True pass validation as 1 or False as 0.
    return all(
        key in left and key in right and type(left[key]) is type(right[key]) and left[key] == right[key]
        for key in left.keys() | right.keys()
        if key not in ignored
    )


def user_options(raw):
    values = dict(raw)
    values.setdefault("abc", False)
    values.setdefault("music", True)
    for name in ("abc", "music", "streaming"):
        if name in values and type(values[name]) is not bool:
            raise ValueError(f"{name} must be a boolean")
    for name, limit in (("batch", 8), ("concurrency", 4)):
        values[name] = bounded_int(name, values.get(name, 1), 1, limit)
    for name, low, high in (("seed", -1, 0xFFFFFFFF), ("steps", 0, 100), ("redo", 12, 32), ("score_batch", 4, 8)):
        if values.get(name) not in (None, ""):
            values[name] = bounded_int(name, values[name], low, high)
    for name, choices in (("redo", (12, 16, 32)), ("score_batch", (4, 8))):
        if name in values and values[name] not in choices:
            raise ValueError(f"Invalid {name}")
    for field in ("caption", "lyrics", "score"):
        if field in values:
            values[field] = clean_text(values[field], field)
    caption = values.get("caption", "").strip()
    if not caption or len(caption) + len(values.get("lyrics", "").strip()) > 4096:
        raise ValueError("请填写音乐描述。描述和歌词合计最多 4096 个字符。")
    validate_sampling(values)
    validate_score(values.get("score", ""))
    for name in ("duration", "max_duration", "bpm", "cfg_scale"):
        if isinstance(values.get(name), bool):
            raise ValueError(f"Invalid {name}")
    for name in ("duration", "max_duration", "bpm"):
        if values.get(name) in (0, "0", 0.0, ""):
            values[name] = None
        if values.get(name) is not None and not 0.08 <= float(values[name]) < float("inf"):
            raise ValueError(f"{name} 需要为 0（自动）或至少 0.08 秒。")
    if values.get("bpm") and float(values["bpm"]) > 300:
        raise ValueError("BPM must be at most 300")
    if values.get("cfg_scale") not in (None, "") and not 1 <= float(values["cfg_scale"]) <= 20:
        raise ValueError("CFG must be between 1 and 20")
    if values.get("source"):
        values["source"] = key(values["source"])
    encode(values)
    return values


def warnings_for(request, options):
    msgs = []
    text = (
        options["lyrics"].replace("\r", "\n")
        if "\r\n" not in options["lyrics"]
        else options["lyrics"].replace("\r\n", "\n")
    )
    text = "\n".join(line.strip() for line in text.splitlines())
    count = len(f"# Caption\n{options['caption']}\n\n# Lyric\n{text}\n")
    if count > 4096:
        msgs.append(f"LM template truncates at character 4096 ({count - 4096} trailing characters).")
    if request.get("score", "").strip() != options.get("score", ""):
        msgs.append("Incomplete trailing ABC bars were removed")
    if request.get("duration") and float(request["duration"]) != options["duration"]:
        msgs.append(f"Target length limited to {options['duration']} seconds.")
    return [dict(event="warning", message=m) for m in msgs]


class Controller(Media, Profiles):
    def __init__(self, folder, *, factory=Executor, check=preflight):
        self.store = Store(folder)
        self.out = self.store.root
        self.lock = self.store.lock
        self.changed = threading.Condition(self.lock)
        self.factory = factory
        self.check = check
        self.engine = None
        self.selection = None
        self.config = None
        self.info = {"readiness": "cold", "mode": "live"}
        self.active = []
        # Each member publishes a durable finish before the worker sends group idle.
        # A finished member can be queued again, but cannot start before idle.
        self.draining = set()
        self.waiting = []
        self.startup = {}
        self.download = Download()
        self.media_lock = threading.RLock()
        self.profile_id = None
        self.busy_media = 0
        self.closing = False
        self.pump_done = True
        self.warm_waiters = 0
        try:
            self._recover_profiles()
        except Exception:
            self.store.close()
            raise

    def snapshot(self):
        with self.lock:
            return dict(
                self.info,
                mode="live",
                busy=bool(self.active or self.draining or self.waiting or self.profile_id or self.busy_media),
                current=next(iter(self.active), None),
                running=self.active.copy(),
                queued=self.waiting.copy(),
                readiness="profiling" if self.profile_id else self.info["readiness"],
            )

    def defaults(self):
        return self.store.read("settings", {})

    def settings(self):
        values = self.defaults()
        return {**values.get("launch", {}), "models": values.get("models", "auto")}

    def select(self, options):
        with self.lock:
            if (
                self.engine
                and not self.engine.closed
                and self.selection is not None
                and self.info["readiness"] != "failed"
            ):
                current = {k: v for k, v in self.config.items() if k != "fingerprint"}
                if same_options(self.selection, options) or same_options(current, options, {"fingerprint"}):
                    return current
                ignored = inactive_options(current) - {"fingerprint", "mode", "tier"}
                if same_options(self.selection, options, ignored):
                    # Preserve automatic placement while our own loaded model occupies VRAM.
                    # Resolve the changed controls as usual so their ranges still get checked.
                    for name in ignored:
                        if name in options:
                            current[name] = options[name]
                        else:
                            current.pop(name, None)
                    return resolve(current)
            return resolve(options)

    def open_engine(self, config=None, *, wake=False, verify=False):
        with self.lock:
            if self.closing:
                raise RuntimeError("ACE executor is shutting down")
            if wake and self.profile_id:
                raise RuntimeError("Wait for the current benchmark before loading models")
            if config is None and self.engine and not self.engine.closed:
                cfg = self.config.copy()
            else:
                cfg = self.select(config if config is not None else self.settings())
            if wake or verify:
                cfg["fingerprint"] = self.check(cfg, verify)
            same = (
                self.engine
                and not self.engine.closed
                and self.info.get("readiness") != "failed"
                and same_options(self.config, cfg, inactive_options(cfg))
            )
            if (
                same
                and "fingerprint" in cfg
                and self.config.get("fingerprint", cfg["fingerprint"]) != cfg["fingerprint"]
            ):
                same = False
            if not same:
                if self.warm_waiters and self.info["readiness"] == "warming":
                    raise RuntimeError("Wait for ACE model loading to finish before changing the runtime")
                self.release()
                try:
                    self.engine = self.factory(self.out, cfg)
                    self.config = cfg
                    self.selection = dict(config if config is not None else self.settings())
                    self.startup = {"loads": [], "hardware": {}, "models_root": cfg["models"]}
                    self.info = capabilities(self.engine.info)
                    threading.Thread(target=self._pump, args=(self.engine,), name="AMF-events", daemon=True).start()
                    self.pump_done = False
                except BaseException as exc:
                    self._loading_failed(self.engine, str(exc))
                    raise
            else:
                if "fingerprint" in self.config:
                    cfg.setdefault("fingerprint", self.config["fingerprint"])
                # A downstream node passes the resolved output. Keep the loader's raw auto choices.
                if config is not None and (
                    not same_options(cfg, config, {"fingerprint"})
                    or not same_options(cfg, self.config, {"fingerprint"})
                ):
                    self.selection = dict(config)
                self.config = cfg
            if wake and self.info["readiness"] == "cold":
                self.info["readiness"] = "warming"
                try:
                    self.engine.call("wake")
                except Exception as exc:
                    self._loading_failed(self.engine, str(exc))
                    raise
            return self.engine

    def _loading_failed(self, engine, reason):
        if self.engine is engine:
            if not self.closing and not self.snapshot()["busy"]:
                self.release()
            self.info.update(readiness="failed", error=reason)

    def ready(self, config=None, interrupt=None, *, verify=False):
        engine, _ = self.ready_with_config(config, interrupt, verify=verify)
        return engine

    def ready_with_config(self, config=None, interrupt=None, *, verify=False):
        with self.changed:
            engine = self.open_engine(config, wake=True, verify=verify)
            # Waiting releases the lock. A compatible request can reuse this process
            # with different inactive controls before the current request resumes.
            selected = dict(self.config or {})
            self.warm_waiters += 1
            try:
                while self.engine is engine and self.info["readiness"] == "warming":
                    if interrupt:
                        interrupt()
                    self.changed.wait(0.25)
            except BaseException:
                if (
                    self.engine is engine
                    and self.warm_waiters == 1
                    and not self.closing
                    and not self.snapshot()["busy"]
                    and self.info["readiness"] == "warming"
                ):
                    self.release()
                raise
            finally:
                self.warm_waiters -= 1
            if self.engine is engine and self.info["readiness"] == "failed":
                reason = self.info.get("error") or "Worker reported a failed startup"
                self._loading_failed(engine, reason)
                raise RuntimeError(f"ACE model loading failed: {reason}. Check {engine.log}")
            if self.engine is not engine or self.info["readiness"] != "ready":
                raise RuntimeError("ACE model loading failed or was interrupted. Check " + str(engine.log))
            return engine, selected

    def release(self, force=False):
        with self.lock:
            if (self.active or self.draining or self.waiting or self.busy_media or self.profile_id) and not force:
                raise RuntimeError("Wait for ACE jobs to finish before changing the runtime")
            if self.closing:
                raise RuntimeError("ACE executor is shutting down")
            self.closing = True
            try:
                if self.engine:
                    self.engine.close()
                    if force and (self.active or self.draining):
                        # A single reader must consume the final checkpoint in sequence.
                        self.changed.wait_for(lambda: self.pump_done, timeout=5)
            finally:
                self.engine = self.selection = self.config = None
                self.pump_done = True
                self.startup = {}
                self.info = {"readiness": "cold", "mode": "live"}
                pending = self.active + self.waiting
                self.active.clear()
                self.draining.clear()
                self.waiting.clear()
                self.closing = False
                self.changed.notify_all()
                for sid in pending:
                    j = self.store.get(sid)
                    if j["status"] not in TERMINAL:
                        status = "paused" if j.get("checkpoint") or not j["samples"] else "failed"
                        self.store.save(j, [dict(event="warning", message="ACE executor closed")], status)

    def _pump(self, engine):
        while True:
            event = engine.events.get()
            with self.changed:
                if self.engine is not engine:
                    return
                try:
                    kind = event["kind"]
                    data = event.get("data")
                    if kind == "exit":
                        self.pump_done = True
                        if self.closing:
                            return
                        raise RuntimeError(event["message"])
                    if kind == "capabilities":
                        self.info = capabilities(data)
                    elif kind in ("hardware", "warmup_metrics"):
                        self.startup[kind] = data
                    elif kind == "model_load":
                        self.startup["loads"].append(data)
                    elif kind == "profile":
                        self.profile_event(event)
                    elif kind == "idle":
                        for sid in self.active:
                            j = self.store.get(sid)
                            if j["status"] not in TERMINAL:
                                self.store.save(
                                    j,
                                    [dict(event="error", message="Executor ended without a terminal event")],
                                    "failed",
                                )
                        self.active.clear()
                        self.draining.clear()
                        self._schedule()
                    elif kind == "barrier":
                        event["signal"].set()
                    elif "job" in event:
                        try:
                            self._apply(event)
                        except (KeyError, TypeError, ValueError, RuntimeError) as exc:
                            # A malformed event belongs to one attempt. Do not abort its siblings.
                            try:
                                job = self.store.get(event["job"])
                            except (KeyError, ValueError):
                                continue
                            if job.get("attempt") == event.get("attempt") and job["status"] not in TERMINAL:
                                self.store.save(job, [dict(event="error", message=str(exc))], "failed")
                                self._finish_member(job["id"])
                except Exception as exc:
                    self.info.update(readiness="failed", error=str(exc))
                    for sid in self.active + self.waiting:
                        j = self.store.get(sid)
                        if j["status"] not in TERMINAL:
                            self.store.save(j, [dict(event="error", message=str(exc))], "failed")
                    self.active.clear()
                    self.draining.clear()
                    self.waiting.clear()
                finally:
                    self.changed.notify_all()
                if event.get("kind") == "exit":
                    return

    def _finish_member(self, sid):
        if sid in self.active:
            self.active.remove(sid)
            self.draining.add(sid)

    def _apply(self, event):
        if event["job"] in self.draining:
            return
        j = self.store.get(event["job"])
        seq = event["sequence"]
        if j["status"] in TERMINAL or j.get("attempt") != event["attempt"] or seq <= j["engine_seq"]:
            return
        if seq != j["engine_seq"] + 1:
            raise RuntimeError("Gap in ACE execution events")
        j.update(engine_seq=seq, elapsed=event.get("elapsed", j["elapsed"]))
        kind = event["kind"]
        status = None
        extra = []
        if kind == "started":
            status = "pausing" if j.get("intent") else "running"
        elif kind == "progress":
            extra = [event["data"]]
        elif kind == "checkpoint":
            if event["samples"] != j["samples"]:
                raise RuntimeError("Invalid checkpoint sample count")
            if not re.fullmatch(r"compute-[0-9a-f]{32}\.npz|state\.npz", event["file"]):
                raise ValueError("Unexpected checkpoint filename")
            j["checkpoint"] = event["file"]
        elif kind == "finished":
            status = event["outcome"]
            if status not in TERMINAL:
                extra = [dict(event="error", message=f"Invalid final status: {status}")]
                status = "failed"
            if status == "paused" and j.get("intent") == "stop":
                status = "stopped"
            if status in ("complete", "paused", "stopped") and j.get("checkpoint"):
                try:
                    # The worker has flushed both files. Avoid reading long recordings
                    # under the controller lock. Restore checks PCM values separately.
                    meta = self.store.verify(j, scan_audio=False)
                    state = meta.get("state") or {}
                    if status == "complete":
                        j["plan"] = state.get("plan", "")
                        j["token_count"] = len(state.get("music_tokens", []))
                        if state.get("abc"):
                            j["abc"] = state["abc"].strip()
                except Exception as exc:
                    # A broken checkpoint must not terminate unrelated batch members.
                    status = "failed"
                    extra = [dict(event="error", message=f"Invalid final checkpoint: {exc}")]
        self.store.save(j, extra, status)
        if status in TERMINAL:
            self._finish_member(j["id"])

    def _schedule(self):
        if (
            self.closing
            or self.active
            or self.draining
            or not self.waiting
            or self.info["readiness"] != "ready"
            or self.profile_id
        ):
            return
        while self.waiting:
            try:
                specs = self._prepare_group()
                self.engine.call("start", dict(jobs=specs))
                return
            except Exception as exc:
                # An invalid checkpoint can reject one assignment while the executor
                # is still healthy. Only transport failures affect the remaining queue.
                rejected = bool(self.active) and isinstance(exc, ValueError) and not self.engine.closed
                affected = self.active.copy() if rejected else self.active + self.waiting
                for sid in affected:
                    self.store.save(self.store.get(sid), [dict(event="error", message=str(exc))], "failed")
                self.active.clear()
                self.changed.notify_all()
                if not rejected:
                    self.waiting.clear()
                    raise

    def _prepare_group(self):
        first = self.store.get(self.waiting[0])
        capacity = 1 if first.get("checkpoint") else first["capacity"]
        specs, entries = [], []
        for sid in self.waiting.copy():
            if len(specs) >= capacity:
                break
            j = self.store.get(sid)
            if specs and (j.get("checkpoint") or j["group_key"] != first["group_key"]):
                continue
            j.update(attempt=uuid4().hex, engine_seq=0, intent=None)
            entries.append((j, (), None))
            specs.append({k: j[k] for k in ("id", "attempt", "options", "checkpoint", "elapsed")})
            if j["checkpoint"] == "state.npz" or j["checkpoint"] and j.get("abc"):
                specs[-1]["legacy_abc"] = j.get("abc", "")
        self.store.save_batch(entries)
        for spec in specs:
            self.waiting.remove(spec["id"])
            self.active.append(spec["id"])
        return specs

    def submit(self, raw, config=None, interrupt=None):
        raw = user_options(raw)
        self.store.check_workspace(raw.get("workspace"))
        if raw.get("source"):
            self.store.get(raw["source"])
        if float(raw.get("cfg_scale") or 1) != 1:
            cfg = (
                self.config
                if config is None and self.engine and not self.engine.closed
                else self.select(config if config is not None else self.settings())
            )
            if cfg["audio_backend"] != "mlx":
                raise ValueError("This audio backend only supports CFG = 1")
        engine, selected = self.ready_with_config(config, interrupt)
        with self.lock:
            if self.closing or self.engine is not engine or self.profile_id:
                raise RuntimeError("Runtime changing or benchmark in progress")
            if self.config["audio_backend"] != "mlx" and float(raw.get("cfg_scale") or 1) != 1:
                raise ValueError("This audio backend only supports CFG = 1")
            self.store.check_workspace(raw.get("workspace"))
            normalized = []
            first = engine.call("normalize", raw)
            for i in range(raw["batch"]):
                norm = (
                    first
                    if not i
                    else engine.call(
                        "normalize_next", dict(input=raw, index=i, first_seed=first["options"]["seed"])
                    )
                )
                norm["options"]["seed"] &= 0xFFFFFFFF
                normalized.append(norm)
            batch, entries = [], []
            try:
                for norm in normalized:
                    j = self.store.new(norm["options"], raw, selected)
                    batch.append(j["id"])
                    if raw.get("source"):
                        original = self.store.get(raw["source"])
                        j.update(source=original["id"])
                        j["song"]["workspace"] = raw.get("workspace") or original["song"]["workspace"]
                    j.update(capacity=norm["capacity"], group_key=norm["group_key"])
                    entries.append((j, warnings_for(raw, j["options"]), "queued"))
                self.store.save_batch(entries)
            except Exception:
                for sid in batch:
                    self.store.directory(sid).rmdir()
                raise
            self.waiting.extend(batch)
            self._schedule()
            return dict(self.store.public(self.store.get(batch[0])), batch=batch)

    def wait(self, ids, tick=None, *, drain_group=True):
        ids = tuple(ids)
        with self.changed:
            while True:
                jobs = [self.store.get(sid) for sid in ids]
                if tick:
                    try:
                        tick(jobs)
                    except BaseException:
                        for j in jobs:
                            if j["status"] not in TERMINAL:
                                try:
                                    self.control(j["id"], "pause")
                                except Exception:
                                    logging.getLogger(__name__).exception(
                                        "Could not pause %s after interruption", j["id"]
                                    )
                        raise
                if all(j["status"] in TERMINAL for j in jobs):
                    if not any(s in self.active or s in self.draining for s in ids):
                        return jobs
                    # A pause/stop command addresses one member, even if its batch keeps playing.
                    if not drain_group and any(
                        s not in ids and self.store.get(s)["status"] not in TERMINAL for s in self.active
                    ):
                        return jobs
                self.changed.wait(0.25)

    def _restart(self, sid, interrupt=None):
        j = self.store.get(sid)
        if j["options"].get("upload"):
            raise ValueError("An upload has no generation state. Use Transcribe or Cover.")
        if j["samples"] and not j.get("checkpoint"):
            raise ValueError("Cannot resume recorded audio without its generation checkpoint")
        meta = self.store.verify(j)
        if j["samples"] and not (meta or {}).get("state"):
            raise ValueError("Recorded audio has no generation state in its checkpoint")
        cfg = j["config"]
        if cfg and self.check(cfg, False) != cfg.get("fingerprint"):
            raise ValueError("Model files changed since this session. Restore the original revision.")
        engine = self.ready(cfg or None, interrupt)
        if j["options"].get("loop_depth", 2) != self.config["loop_depth"]:
            raise ValueError("Set the original loop depth before continuing")
        if j["options"].get("flash_precision") not in (None, self.info.get("flash_precision")):
            raise ValueError("Restore the original LM precision")
        return engine

    def control(self, sid, action, data=None, *, interrupt=None):
        data = data or {}
        with self.lock:
            j = self.store.get(sid)
            if action in ("pause", "stop"):
                if sid in self.waiting:
                    self.store.save(j, status="paused" if action == "pause" else "stopped")
                    self.waiting.remove(sid)
                elif sid in self.active and j["status"] not in TERMINAL:
                    if j.get("intent") in ("pause", "stop"):
                        if action == "stop" and j["intent"] != "stop":
                            j["intent"] = "stop"
                            self.store.save(j)
                        return self.store.public(j)
                    j["intent"] = action
                    self.engine.call("cancel", dict(id=sid, attempt=j["attempt"]))
                    self.store.save(j, status="pausing")
                elif action == "stop" and j["status"] == "paused":
                    self.store.save(j, status="stopped")
                self.changed.notify_all()
                return self.store.public(j)
            if action not in ("resume", "retake"):
                raise ValueError("Unknown control")
            if action == "resume" and j["status"] != "paused":
                raise ValueError("Only a paused version can resume")
            if action == "retake" and (
                self.draining
                or self.active
                and self.active != [sid]
                or not j["checkpoint"]
                and sid not in self.active
            ):
                raise ValueError("Retake needs an existing generation and an idle executor or the active source")
            if action == "retake":
                seed = bounded_int("seed", data.get("seed", -1), -1, 0xFFFFFFFF)
                if "abc_prefix" in data:
                    if type(data.get("music", True)) is not bool:
                        raise ValueError("music must be a boolean")
                    if not j["options"].get("abc") or j.get("score_source") == "sheetsage2":
                        raise ValueError("按小节重做需要原曲生成时的 ABC 乐谱。转录的乐谱请接入改编节点。")
                    data = dict(data, abc_prefix=retake_prefix(j.get("abc", ""), data["abc_prefix"]))
                else:
                    if type(data.get("seconds", 0)) not in (float, int, str):
                        raise ValueError("Retake requires a numeric time")
                    try:
                        seconds = float(data.get("seconds", 0))
                    except (ValueError, OverflowError) as exc:
                        raise ValueError("Retake requires a numeric time") from exc
                    if not math.isfinite(seconds) or not 0 <= seconds <= j["samples"] / 48000:
                        raise ValueError("Retake time exceeds the recorded audio range")
            engine = self.engine if sid in self.active else None
        if engine is None:
            engine = self._restart(sid, interrupt)
        with self.lock:
            if self.closing or self.engine is not engine or self.profile_id:
                raise RuntimeError("Runtime busy")
            j = self.store.get(sid)
            if action == "resume":
                if j["status"] != "paused" or sid in self.active:
                    raise ValueError("Wait for the paused group to finish")
                j["intent"] = None
                self.store.save(j, status="queued")
            else:
                if self.draining or (self.active and self.active != [sid]):
                    raise ValueError("Wait for other ACE jobs to finish before retaking")
                cut = dict(abc_prefix=data["abc_prefix"]) if "abc_prefix" in data else dict(seconds=seconds)
                request = dict(
                    j["request"],
                    seed=seed,
                    batch=1,
                    concurrency=1,
                    source=sid,
                    workspace=j["song"]["workspace"],
                    retake=cut,
                )
                if "abc_prefix" in data and "music" in data:
                    request["music"] = data["music"]
                    cut["music"] = data["music"]
                branch = self.store.new(j["options"], request, j["config"] or self.config)
                branch.update(attempt=uuid4().hex, group_key=j["group_key"], capacity=1, source=sid)
                branch["song"].update(title=j["song"]["title"], workspace=j["song"]["workspace"])
                self.store.save(branch)
                payload = dict(
                    id=branch["id"],
                    attempt=branch["attempt"],
                    seed=seed,
                    source={k: j.get(k) for k in ("id", "attempt", "checkpoint", "options")},
                )
                if j["checkpoint"] == "state.npz" or "abc_prefix" in data:
                    payload["source"].update(legacy_abc=j.get("abc", ""), elapsed=j["elapsed"])
                if "abc_prefix" in data:
                    payload["abc_prefix"] = str(data["abc_prefix"])
                    if "music" in data:
                        payload["music"] = bool(data["music"])
                else:
                    payload["seconds"] = seconds
                try:
                    result = engine.call("retake", payload)
                except Exception as e:
                    self.store.save(branch, [dict(event="error", message=str(e))], "failed")
                    raise
                # Apply the branch's original-attempt prefix events before scheduling a new attempt.
                marker = threading.Event()
                engine.events.put(dict(kind="barrier", signal=marker))
                self.changed.wait_for(
                    lambda: marker.is_set() or self.engine is not engine or self.pump_done, timeout=30
                )
                if (
                    not marker.is_set()
                    or self.engine is not engine
                    or self.closing
                    or self.info["readiness"] != "ready"
                    or self.pump_done
                ):
                    self.store.save(
                        self.store.get(branch["id"]), [dict(event="error", message="Retake interrupted")], "failed"
                    )
                    raise RuntimeError("Retake did not publish its checkpoint")
                branch = self.store.get(branch["id"])
                if branch["status"] == "failed":
                    raise RuntimeError(branch.get("error") or "Retake failed")
                branch.update(options=result["options"], checkpoint=result["checkpoint"])
                if sid in self.active:
                    try:
                        self.control(sid, "pause")
                    except Exception as exc:
                        self.store.save(
                            branch, [dict(event="warning", message=f"Source pause failed: {exc}")], "paused"
                        )
                        raise
                self.store.save(branch, status="queued")
                j = branch
            self.waiting.insert(0, j["id"])
            self._schedule()
            return dict(self.store.public(j), batch=[j["id"]])

    def import_legacy(self, *, report=False):
        from .legacy import import_versions

        with self.lock:
            self.busy_media += 1
        try:
            result = import_versions(self.store)
            return result if report else result["imported"]
        finally:
            with self.changed:
                self.busy_media -= 1
                self.changed.notify_all()
