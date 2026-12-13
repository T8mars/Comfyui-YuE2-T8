"""Durable, cancellable performance reports (using the upstream report schema)."""

from __future__ import annotations

import json
import statistics
import time
from threading import Event, Thread
from uuid import uuid4

from .assets import ENGINE
from .store import encode, key

STAGES = ("plan", "abc", "music")


def distribution(series):
    nums = [x for x in series if isinstance(x, (float, int))]
    return (
        dict(n=len(nums), mean=statistics.mean(nums), sd=statistics.stdev(nums) if len(nums) > 1 else None)
        if nums
        else None
    )


def enrich(row):
    good = [s for s in row.get("samples", []) if s.get("status") == "ok"]
    for sample in good:
        if sample.get("audio_seconds"):
            sample["rtf"] = sample["generation_seconds"] / sample["audio_seconds"]
        for field, stage in (
            ("dit_seconds", "dit"),
            ("condition_seconds", "dit_condition"),
            ("decoder_seconds", "decoder"),
        ):
            secs = [w["seconds"] for w in sample.get("windows", []) if w.get("event") == stage]
            if secs:
                sample.setdefault(field, sum(secs))
        times = []
        for stage in STAGES:
            s = sample.get("stages", {}).get(stage, {})
            spans = s.get("spans", [])
            if spans:
                first = next(
                    (
                        v["start"] + v["first_output_seconds"]
                        for v in spans
                        if v.get("first_output_seconds") is not None
                    ),
                    None,
                )
                if first is not None:
                    s["first_token_seconds"] = first - spans[0]["start"]
            if s.get("seconds") is not None:
                times.append(s["seconds"])
        if len(times) == 3:
            sample.setdefault("ar_seconds", sum(times))
    stats = dict(version=2, ar_stages={})
    for k in (
        "audio_seconds",
        "generation_seconds",
        "first_pcm_seconds",
        "rtf",
        "ar_seconds",
        "dit_seconds",
        "condition_seconds",
        "decoder_seconds",
        "other_seconds",
        "playback_wait_seconds",
        "export_seconds",
    ):
        stats[k] = distribution(s.get(k) for s in good)
    for k in STAGES:
        ar = [s.get("stages", {}).get(k, {}) for s in good]
        stats[k] = distribution(s.get("tok_s") for s in ar)
        stats["ar_stages"][k] = {
            f: distribution(s.get(f) for s in ar) for f in ("tokens", "seconds", "first_token_seconds")
        }
    if stats["rtf"] and stats["rtf"]["mean"]:
        r = stats["rtf"]
        stats["speed"] = 1 / r["mean"]
        stats["inverse_rtf"] = dict(
            n=r["n"], mean=stats["speed"], sd=r["sd"] / r["mean"] ** 2 if r["sd"] is not None else None
        )
    row["statistics"] = stats


def validate_row(row):
    if (
        not isinstance(row, dict)
        or not isinstance(row.get("status"), str)
        or not isinstance(row.get("samples", []), list)
    ):
        raise ValueError("Invalid benchmark row")
    for sample in row.get("samples", []):
        if not isinstance(sample, dict) or "id" not in sample:
            raise ValueError("Invalid benchmark sample")
    summary = row.get("summary", {})
    memory = row.get("memory") or {}
    if (
        not isinstance(summary, dict)
        or not isinstance(memory, dict)
        or not isinstance(summary.get("stages", {}), dict)
    ):
        raise ValueError("Invalid benchmark metrics")
    metrics = [summary.get("realtime"), memory.get("device_peak_increase_mib")]
    for stage in summary.get("stages", {}).values():
        if not isinstance(stage, dict):
            raise ValueError("Invalid benchmark stage")
        metrics.append(stage.get("tok_s"))
    if any(v is not None and type(v) not in (int, float) for v in metrics):
        raise ValueError("Invalid numeric benchmark metric")


def validate_plan(data):
    suite = data.get("suite", {})
    if not isinstance(suite, dict) or not isinstance(suite.get("samples", []), list):
        raise ValueError("Invalid benchmark suite")
    device = data.get("device") or {}
    if not isinstance(device, dict) or not isinstance(device.get("gpu") or {}, dict):
        raise ValueError("Invalid benchmark device")
    if not isinstance(data.get("rows"), list):
        raise ValueError("Invalid benchmark rows")
    for row in data["rows"]:
        validate_row(row)


def finish_rows(report):
    for row in report["rows"]:
        if row["status"] in ("running", "pending"):
            row["status"] = "interrupted"
    report["progress"] = None


def cell(value):
    if value is None:
        return "—"
    return " ".join(str(value).splitlines()).replace("|", r"\|")


def markdown(report):
    if not report:
        raise KeyError("No benchmark report available")
    lines = [
        "# ACE Music · " + report["id"],
        "",
        cell(report["status"]),
        "",
        "| Backend | Precision | Mode | Concurrency | Status | OK / attempted | First audio (s) | Generation (s) | RTF | Peak Δ (MiB) | Reason |",
        "|---|---|---|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in report["rows"]:
        stats = row.get("statistics", {})
        vals = [row.get(k, "") for k in ("backend", "precision", "mode", "concurrency")]
        samples = row.get("samples", [])
        succeeded = sum(s.get("status") == "ok" for s in samples)
        vals.extend([row["status"], f"{succeeded} / {len(samples)}"])
        vals.extend(
            round(stats[k]["mean"], 4) if stats.get(k) else "—"
            for k in ("first_pcm_seconds", "generation_seconds", "rtf")
        )
        vals.append((row.get("memory") or {}).get("device_peak_increase_mib", "—"))
        vals.append(row.get("reason"))
        lines.append("| " + " | ".join(map(cell, vals)) + " |")
    for field in ("error", "restore_error"):
        if report.get(field):
            lines.extend(["", cell(report[field])])
    return "\n".join(lines) + "\n"


class Profiles:
    def _read_report(self, file):
        try:
            data = json.loads(file.read_text("utf-8"))
            if (
                not isinstance(data, dict)
                or key(data["id"]) != file.parent.name
                or not isinstance(data["status"], str)
                or type(data["started_at"]) not in (int, float)
            ):
                raise ValueError("Invalid report structure")
            validate_plan(data)
            for row in data["rows"]:
                if not row.get("statistics"):
                    enrich(row)
            encode(data).encode("utf-8")
            markdown(data)
        except (ValueError, TypeError, AttributeError, KeyError, OSError, ArithmeticError, RecursionError) as exc:
            self.report_errors[file.parent.name] = str(exc)
            raise KeyError("Missing or invalid benchmark report") from exc
        self.report_errors.pop(file.parent.name, None)
        return data

    def _recover_profiles(self):
        self.report_dir = self.out / "profiles"
        self.report_dir.mkdir(exist_ok=True)
        self.report = None
        self.report_errors = {}
        for f in self.report_dir.glob("*/report.json"):
            try:
                report = self._read_report(f)
            except KeyError:
                continue
            if report["status"] == "running":
                report["status"] = "interrupted"
                finish_rows(report)
                try:
                    self._save_report(report)
                except OSError as exc:
                    self.report_errors[f.parent.name] = str(exc)
            if self.report is None or (report["started_at"], report["id"]) > (
                self.report["started_at"],
                self.report["id"],
            ):
                self.report = report

    def _save_report(self, report=None):
        r = self.report if report is None else report
        folder = self.report_dir / key(r["id"])
        for name, body in (("report.json", encode(r)), ("report.md", markdown(r))):
            tmp = folder / (name + ".tmp")
            try:
                tmp.write_text(body, encoding="utf-8")
                tmp.replace(folder / name)
            finally:
                tmp.unlink(missing_ok=True)

    def profile_event(self, msg):
        if not self.profile_id or msg.get("id") != self.profile_id or self.report.get("error"):
            return
        try:
            self._apply_profile(msg["event"], msg["data"])
        except Exception as exc:
            # A damaged report or full disk must not mark the model executor failed.
            self.report["error"] = str(exc) or type(exc).__name__
            try:
                self.stop_profile(self.profile_id)
            except OSError as cancel_error:
                self.report_errors[self.profile_id] = str(cancel_error)

    def _apply_profile(self, event, d):
        if not isinstance(d, dict):
            raise ValueError("Invalid profile event data")
        encode(d).encode("utf-8")
        if event == "progress":
            self.report["progress"] = d
            return
        r = dict(self.report)
        if event == "plan":
            validate_plan(d)
            r.update(
                {k: d[k] for k in ("profile_mode", "selection", "device", "suite", "recipe", "rows") if k in d}
            )
        elif event == "row":
            idx = d.get("index")
            if type(idx) is not int or not 0 <= idx < len(r["rows"]):
                raise ValueError("Invalid profile row index")
            row = {**r["rows"][idx], **d}
            validate_row(row)
            enrich(row)
            encode(row)
            r["rows"] = r["rows"].copy()
            r["rows"][idx] = row
        else:
            raise ValueError("Unknown profile event")
        count = len(r.get("suite", {}).get("samples", []))
        r["total_samples"] = count * len(r["rows"])
        r["completed_samples"] = sum(len(row.get("samples", [])) for row in r["rows"])
        r["resolved_samples"] = sum(
            len(row.get("samples", []))
            if row["status"] in ("pending", "running", "stopped", "interrupted")
            else count
            for row in r["rows"]
        )
        self.report = r
        self._save_report()

    def benchmark(self, data):
        full = data.get("full", False)
        choice = data.get("selection")
        if type(full) is not bool:
            raise ValueError("full must be a boolean")
        if choice is not None and (not isinstance(choice, dict) or not choice):
            raise ValueError("Expected a non-empty profile selection")
        with self.lock:
            if self.snapshot()["busy"] or self.warm_waiters or self.info["readiness"] == "warming":
                raise RuntimeError("Wait for the current task before profiling")
            engine = self.open_engine()
            selection = engine.call("profile_validate", choice) if choice is not None else None
            pid = uuid4().hex
            folder = self.report_dir / pid
            folder.mkdir()
            previous = self.report
            self.report = dict(
                id=pid,
                status="running",
                schema=2,
                version="AMF",
                started_at=time.time(),
                progress=dict(phase="detect"),
                rows=[],
                completed_samples=0,
                resolved_samples=0,
                total_samples=0,
            )
            try:
                self._save_report()
            except Exception:
                self.report = previous
                raise
            self.profile_id = pid

        def run():
            try:
                result = engine.call("profile", dict(id=pid, selection=selection, full=full))
                if not isinstance(result, dict) or result.get("status") not in (
                    "complete",
                    "failed",
                    "stopped",
                    "unavailable",
                ):
                    raise ValueError("Invalid profile result")
                encode(result).encode("utf-8")
            except Exception as exc:
                result = dict(status="failed", error=str(exc))
            # A failed request can still have earlier, useful rows waiting in the event queue.
            with self.changed:
                done = Event()
                engine.events.put(dict(kind="barrier", signal=done))
                self.changed.wait_for(
                    lambda: done.is_set() or self.engine is not engine or self.pump_done, timeout=30
                )
                if not done.is_set() and result["status"] != "failed":
                    result = dict(status="failed", error="Profile event stream closed")
                self._finish_profile(pid, result)

        try:
            Thread(target=run, daemon=True, name="AMF-profile").start()
        except Exception as exc:
            with self.lock:
                self._finish_profile(pid, dict(status="failed", error=str(exc)))
            raise
        return {"id": pid, "accepted": True}

    def _finish_profile(self, pid, result):
        try:
            if self.report.get("error"):
                result = dict(status="failed", error=self.report["error"])
            self.report.update(
                {k: result[k] for k in ("status", "error", "recommendations", "restore_error") if k in result}
            )
            self.report["finished_at"] = time.time()
            finish_rows(self.report)
            self._save_report()
        except Exception as exc:
            self.report.update(status="failed", error=str(exc))
            self.report_errors[pid] = str(exc)
        finally:
            self.profile_id = None
            self.changed.notify_all()

    def stop_profile(self, pid):
        with self.lock:
            if key(pid) != self.profile_id:
                raise ValueError("No matching benchmark")
            (self.report_dir / pid / "cancel").touch()
        return dict(id=pid, stopping=True)

    def history(self):
        records = []
        for file in self.report_dir.glob("*/report.json"):
            with self.lock:
                # A failed final write can leave the on-disk snapshot labelled running.
                if self.report and file.parent.name == self.report["id"] and file.parent.name in self.report_errors:
                    d = self.report
                else:
                    try:
                        d = self._read_report(file)
                    except KeyError:
                        continue
            records.append(
                dict(
                    id=d["id"],
                    status=d["status"],
                    started_at=d["started_at"],
                    version=d.get("version"),
                    groups=len(d["rows"]),
                    device=((d.get("device") or {}).get("gpu") or {}).get("name", ""),
                )
            )
        return sorted(records, key=lambda r: (r["started_at"], r["id"]), reverse=True)

    def profile(self, pid=None, compare=None, compact=False):
        with self.lock:
            if pid == "reference":
                r = json.loads((ENGINE / "acemusic/profile/reference-20261129.json").read_text("utf-8"))
            elif not pid or pid == (self.report or {}).get("id"):
                r = json.loads(encode(self.report))
            else:
                r = self._read_report(self.report_dir / key(pid) / "report.json")
        if not r:
            return None
        for row in r["rows"]:
            if not row.get("statistics"):
                enrich(row)
        if compare:
            base = self.profile(compare)
            sha = r.get("suite", {}).get("sha256")
            match = bool(
                sha and sha == base.get("suite", {}).get("sha256") and r.get("recipe") == base.get("recipe")
            )
            r["comparison"] = dict(id=compare, compatible=match)
            for row in r["rows"] if match else []:
                old = next(
                    (
                        x
                        for x in base["rows"]
                        if x["status"] == "ok"
                        and all(x.get(k) == row.get(k) for k in ("backend", "precision", "mode", "concurrency"))
                    ),
                    None,
                )
                if not old or row["status"] != "ok":
                    continue
                now, before = row.get("summary", {}), old.get("summary", {})
                if before.get("realtime") and now.get("realtime"):
                    row["delta_realtime_percent"] = 100 * (now["realtime"] / before["realtime"] - 1)
                row["delta_stage_tok_s"] = {}
                for stage in STAGES:
                    a, b = [d.get("stages", {}).get(stage, {}).get("tok_s") for d in (now, before)]
                    if a is not None and b is not None:
                        row["delta_stage_tok_s"][stage] = a - b
                gpu = (r.get("device") or {}).get("gpu")
                if gpu and gpu == (base.get("device") or {}).get("gpu"):
                    a, b = [(x.get("memory") or {}).get("device_peak_increase_mib") for x in (row, old)]
                    if a is not None and b is not None:
                        row["delta_device_peak_increase_mib"] = a - b
        if compact:
            for row in r["rows"]:
                samples = row.pop("samples", [])
                row.update(
                    sample_count=len(samples),
                    song_rates=[dict(id=s["id"], stages=s.get("stages")) for s in samples],
                )
                (row.get("memory") or {}).pop("series", None)
        return r
