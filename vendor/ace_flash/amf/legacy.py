"""Read pre-controller session folders without starting an inference process."""

from __future__ import annotations

import json
import math
from zipfile import BadZipFile

from .store import TERMINAL, encode, key


def read_events(path, sid, count):
    rows, warnings = [], []
    cursor = 0
    elapsed = 0.0
    rejected = 0
    if not path.is_file():
        warnings.append("Missing events.jsonl")
    else:
        with path.open("rb") as stream:
            for line in stream:
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if (
                        not isinstance(row, dict)
                        or not isinstance(row.get("event"), str)
                        or row.get("id", sid) != sid
                    ):
                        raise ValueError("Unexpected event")
                    encode(row).encode("utf-8")
                    t = float(row.get("elapsed", elapsed))
                    if not math.isfinite(t) or t < 0:
                        raise ValueError("Bad timing")
                    kind = row["event"]
                    if kind == "audio":
                        end = row["end"]
                        if (
                            type(row["start"]) is not int
                            or row["start"] != cursor
                            or type(end) is not int
                            or not cursor < end <= count
                        ):
                            raise ValueError("Unexpected audio range")
                        cursor = end
                    elif kind in ("abc", "abc_final", "plan") and not isinstance(row.get("text"), str):
                        raise ValueError("Missing text")
                    elif kind in ("error", "warning") and not isinstance(row.get("message"), str):
                        raise ValueError("Missing message")
                    elif kind in ("stage_end", "dit", "decoder", "first_pcm"):
                        if not isinstance(row.get("stage", kind), str) or not math.isfinite(
                            float(row.get("seconds") or 0)
                        ):
                            raise ValueError("Bad stage timing")
                    row["elapsed"] = t
                    elapsed = max(t, elapsed)
                    rows.append(row)
                except (ValueError, KeyError, TypeError, OverflowError):
                    rejected += 1
    if rejected:
        warnings.append(f"Ignored {rejected} invalid legacy events")
    if cursor < count:
        warnings.append(f"Recovered the frame index for samples {cursor} to {count} from the verified recording")
        rows.append(
            dict(event="audio", start=cursor, end=count, sample_rate=48000, recovered=True, elapsed=elapsed)
        )
    return rows, warnings, elapsed


def read_version(db, sid):
    import numpy as np

    folder = db.directory(key(sid))
    checkpoint = folder / "state.npz"
    for name in ("state.npz", "audio.f32", "events.jsonl", "window.npy"):
        if (folder / name).is_symlink():
            raise ValueError("Legacy files must belong to this version")
    stamp = checkpoint.stat()
    with np.load(checkpoint, allow_pickle=False) as saved:
        meta = json.loads(saved["metadata"].item())
        if "pending" not in saved:
            raise ValueError("Missing pending audio")
    if not isinstance(meta, dict) or meta["id"] != sid:
        raise ValueError("Checkpoint ID does not match its directory")
    options = meta["options"]
    count = meta["committed"]
    state = meta.get("state") or {}
    if (
        not isinstance(options, dict)
        or not isinstance(options.get("caption", ""), str)
        or not isinstance(state, dict)
        or type(count) is not int
        or count < 0
    ):
        raise ValueError("Invalid checkpoint header")
    status = meta["status"]
    if status not in TERMINAL:
        if status not in ("created", "queued", "running", "pausing"):
            raise ValueError("Unknown legacy status")
        status = "paused"
    encode(options).encode("utf-8")
    job = db.new(options, options, {}, sid=sid)
    job.update(checkpoint="state.npz", capacity=1, group_key=sid, samples=count)
    db.verify(job)
    rows, warnings, elapsed = read_events(folder / "events.jsonl", sid, count)
    if checkpoint.stat().st_mtime_ns != stamp.st_mtime_ns:
        raise ValueError("Checkpoint changed during import")
    # Final state can include a complete plan/score absent from the event stream.
    for name, kind in (("plan", "plan"), ("abc", "abc_final")):
        text = state.get(name)
        if isinstance(text, str) and text.strip():
            prior = next((r.get("text") for r in reversed(rows) if r["event"] in (name, kind)), None)
            if text != prior:
                rows.append(dict(event=kind, text=text, elapsed=elapsed))
    if isinstance(state.get("metadata"), dict) and state["metadata"]:
        rows.append(dict(event="metadata", metadata=state["metadata"], elapsed=elapsed))
    if isinstance(state.get("music_tokens"), list):
        job["token_count"] = len(state["music_tokens"])
    for row in rows:
        if row["event"] == "fork" and row.get("source"):
            job["source"] = row["source"]
    rows.extend(dict(event="warning", message=msg) for msg in warnings)
    job.update(samples=0, elapsed=elapsed)
    return job, rows, status, stamp.st_mtime, warnings


def import_versions(db):
    report = dict(imported=[], recovered={}, skipped={}, existing=0)
    for file in sorted(db.versions.glob("*/state.npz")):
        sid = file.parent.name
        try:
            key(sid)
            with db.lock:
                if db.db.execute("SELECT 1 FROM song WHERE id=?", (sid,)).fetchone():
                    report["existing"] += 1
                    continue
            job, rows, status, updated, warnings = read_version(db, sid)
            if not db.insert_legacy(job, rows, status, updated):
                report["existing"] += 1
                continue
        except (
            OSError,
            ValueError,
            TypeError,
            AttributeError,
            KeyError,
            IndexError,
            EOFError,
            OverflowError,
            BadZipFile,
        ) as exc:
            report["skipped"][sid] = str(exc) or type(exc).__name__
            continue
        report["imported"].append(sid)
        if warnings:
            report["recovered"][sid] = warnings
    return report
