"""Transactional song index. Model checkpoints and PCM always remain executor-owned."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from uuid import uuid4
from zipfile import BadZipFile
from .prompts import clean_text, folded, same_prompt

TERMINAL = {"paused", "complete", "failed", "stopped"}
DEFAULT_LIBRARY = {"workspaces": [{"id": "default", "name": ""}], "playlists": []}
HISTORY_PAGE_SIZE = 20


def lock_directory(root):
    """An OS lock is released even if a ComfyUI process exits without cleanup."""
    handle = (root / ".amf.lock").open("a+b")
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        raise RuntimeError(f"Another instance owns this ACE library. Set a distinct AMF_DATA for {root}") from exc
    return handle


def key(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{32}", value):
        raise ValueError("Expected a full 32-character session ID")
    return value


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def title(value):
    name = clean_text(value, "name")
    if not name or len(name) > 512:
        raise ValueError("Enter a name of 1–512 characters")
    return name


class Store:
    def __init__(self, folder):
        self.root = Path(folder).resolve()
        self.versions = self.root / "versions"
        self.versions.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.lease = lock_directory(self.root)
        try:
            self._open()
        except BaseException:
            try:
                if hasattr(self, "db"):
                    self.db.close()
            finally:
                self.lease.close()
            raise

    def _open(self):
        self.db = sqlite3.connect(self.root / "amf.sqlite", check_same_thread=False, timeout=15)
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS song(id TEXT PRIMARY KEY, updated REAL, data TEXT);
            CREATE TABLE IF NOT EXISTS event(id TEXT, seq INTEGER, data TEXT, PRIMARY KEY(id,seq));
            CREATE TABLE IF NOT EXISTS kv(name TEXT PRIMARY KEY, data TEXT);
        """)
        for job in self.all():
            if job["status"] not in TERMINAL:
                status = "paused" if job.get("checkpoint") or not job["samples"] else "failed"
                self.save(job, [dict(event="warning", message="Engine stopped before completion")], status)

    def close(self):
        with self.lock:
            try:
                self.db.close()
            finally:
                self.lease.close()

    def directory(self, sid):
        path = self.versions / key(sid)
        if path.resolve().parent != self.versions:
            raise ValueError("Untrusted version path")
        return path

    def new(self, options, request, cfg, *, sid=None):
        sid = key(sid or uuid4().hex)
        self.directory(sid).mkdir(exist_ok=True)
        return dict(
            id=sid,
            options=options,
            request=request,
            config=cfg,
            status="created",
            samples=0,
            seq=0,
            engine_seq=0,
            elapsed=0.0,
            checkpoint=None,
            song=dict(
                title=(options.get("caption") or "Untitled")[:100],
                rating=0,
                workspace=request.get("workspace") or "default",
            ),
        )

    def save(self, job, events=(), status=None):
        self.save_batch([(job, events, status)])
        return job

    def save_batch(self, entries):
        # Keep in-memory cursors aligned with SQLite even if a later insert fails.
        with self.lock:
            updates = []
            with self.db:
                for job, events, status in entries:
                    copy = dict(job)
                    for field in ("warnings", "timing"):
                        if field in copy:
                            copy[field] = copy[field].copy()
                    self._write(copy, events, status)
                    updates.append((job, copy))
            for job, copy in updates:
                job.update(copy)

    def insert_legacy(self, job, events, status, updated):
        with self.lock, self.db:
            if self.db.execute("SELECT 1 FROM song WHERE id=?", (key(job["id"]),)).fetchone():
                return False
            # A copied archive can refer to a workspace absent from this library.
            workspace = job["song"]["workspace"]
            if workspace != "default" and not any(w["id"] == workspace for w in self.collections()["workspaces"]):
                job["song"]["workspace"] = "default"
            self._write(job, events, status, updated=updated)
            return True

    def _write(self, job, events, status, *, updated=None):
        records = list(events)
        if status:
            job["status"] = status
            records.append(dict(event="status", status=status, seed=job["options"].get("seed")))
        for event in records:
            job["seq"] += 1
            record = {"elapsed": job["elapsed"], **event, "id": job["id"], "seq": job["seq"]}
            what = record["event"]
            if what == "status":
                record["samples"] = job["samples"]
            elif what == "audio":
                if record["start"] != job["samples"] or record["end"] < record["start"]:
                    raise ValueError("Non-contiguous PCM report")
                job["samples"] = record["end"]
            elif what in ("abc", "abc_final"):
                job["abc"] = record["text"].split("</abc>")[0].strip()
            elif what == "metadata":
                job["metadata"] = record["metadata"]
            elif what == "plan":
                job["plan"] = record.get("text", "")
            elif what == "fork":
                job["fork"] = record
            elif what == "error":
                job["error"] = record["message"]
            elif what == "warning":
                job.setdefault("warnings", []).append(record["message"])
            elif what in ("stage_end", "dit", "decoder", "first_pcm"):
                timing = job.setdefault("timing", {})
                name = record.get("stage", what)
                timing[name] = timing.get(name, 0) + float(
                    record["elapsed"] if what == "first_pcm" else record.get("seconds") or 0
                )
            self.db.execute("INSERT INTO event VALUES(?,?,?)", (job["id"], job["seq"], encode(record)))
        job["updated"] = time.time() if updated is None else updated
        self.db.execute("INSERT OR REPLACE INTO song VALUES(?,?,?)", (job["id"], job["updated"], encode(job)))

    def get(self, sid):
        with self.lock:
            row = self.db.execute("SELECT data FROM song WHERE id=?", (key(sid),)).fetchone()
        if not row:
            raise KeyError("Unknown ACE session")
        return json.loads(row[0])

    def events(self, sid, since=0):
        with self.lock:
            job = self.get(sid)
            cursor = max(0, int(since))
            rows = self.db.execute(
                "SELECT data FROM event WHERE id=? AND seq>? ORDER BY seq LIMIT 256", (sid, min(cursor, job["seq"]))
            ).fetchall()
            events = [json.loads(r[0]) for r in rows]
            next_since = events[-1]["seq"] if events else min(cursor, job["seq"])
            return dict(status=job["status"], events=events, next_since=next_since, more=next_since < job["seq"])

    def all(self):
        with self.lock:
            return [json.loads(row[0]) for row in self.db.execute("SELECT data FROM song ORDER BY updated DESC")]

    def read(self, name, default=None):
        with self.lock:
            result = self.db.execute("SELECT data FROM kv WHERE name=?", (name,)).fetchone()
            return json.loads(result[0]) if result else default

    def write(self, name, value):
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO kv VALUES(?,?)", (name, encode(value)))
        return value

    @staticmethod
    def public(job):
        song = job["song"].copy()
        stamp = job.get("artwork") or ("final" if job["status"] in ("complete", "stopped") else "draft")
        song["cover"] = f"/api/amf/api/sessions/{job['id']}/cover?v={stamp}"
        return {
            **{
                k: job[k]
                for k in (
                    "id",
                    "status",
                    "samples",
                    "options",
                    "updated",
                    "metadata",
                    "abc",
                    "error",
                    "timing",
                    "warnings",
                    "fork",
                    "seq",
                    "elapsed",
                    "source",
                    "plan",
                    "token_count",
                    "capacity",
                    "request",
                    "score_source",
                    "transcribe_seconds",
                )
                if k in job
            },
            "song": song,
        }

    def _has_recording(self, job, retake):
        try:
            folder = self.directory(job["id"])
            if not job["samples"] or (folder / "audio.f32").stat().st_size != job["samples"] * 8:
                return False
            if retake:
                name = job.get("checkpoint")
                return bool(
                    isinstance(name, str)
                    and re.fullmatch(r"compute-[0-9a-f]{32}\.npz|state\.npz", name)
                    and (folder / name).is_file()
                    and (folder / name).stat().st_size
                )
            return True
        except (ValueError, OSError):
            return False

    def history_page(self, params):
        """Return one snapshot for both the native selection and its match list."""
        query = folded(str(params.get("q", "")))
        offset = max(0, int(params.get("offset", 0)))
        playlist = (params.get("playlist") or "").strip()
        workspace = (params.get("workspace") or "").strip()
        ids = None
        with self.lock:
            if playlist:
                ids = next((set(p["songs"]) for p in self.collections()["playlists"] if p["id"] == playlist), set())
                if not ids:
                    return [], False
            jobs = self.all()
        results = []
        status = params.get("status")
        for j in jobs:
            if status == "audio":
                if j["status"] != "complete" or not j["samples"]:
                    continue
            elif status == "retake_2s":
                if (
                    j["status"] not in ("complete", "stopped")
                    or j["options"].get("upload")
                    or not j.get("checkpoint")
                    or j["samples"] <= 2 * 48000
                ):
                    continue
            elif status not in (None, "", "any", j["status"]):
                continue
            if ids is not None and j["id"] not in ids:
                continue
            s = j["song"]
            if workspace and s["workspace"] != workspace:
                continue
            o = j["options"]
            fields = (j["id"], s["title"], o.get("caption"), o.get("lyrics"), o.get("seed"))
            if query and not any(query in folded(str(v)) for v in fields if v is not None):
                continue
            if status in ("audio", "retake_2s") and not self._has_recording(j, status == "retake_2s"):
                continue
            results.append(j)
        sort = params.get("sort")
        results.sort(
            key=lambda j: (
                -j["song"]["rating"] if sort == "liked" else 0,
                j["updated"] if sort == "oldest" else -j["updated"],
                j["id"],
            )
        )
        end = offset + HISTORY_PAGE_SIZE
        return results[offset:end], len(results) > end

    def listing(self, params):
        jobs, more = self.history_page(params)
        sessions = [
            dict(
                **self.public(j)["song"],
                id=j["id"],
                caption=j["options"].get("caption", ""),
                status=j["status"],
                seconds=j["samples"] / 48000,
                seed=j["options"].get("seed"),
                updated=j["updated"],
            )
            for j in jobs
        ]
        return {"sessions": sessions, "more": more}

    def check_workspace(self, workspace):
        if workspace is not None and not isinstance(workspace, str):
            raise ValueError("Expected a workspace ID")
        if workspace and not any(w["id"] == workspace for w in self.collections()["workspaces"]):
            raise ValueError("Unknown workspace")

    def change_song(self, sid, data):
        with self.lock:
            j = self.get(sid)
            original = j["song"].copy(), j["options"].copy()
            if "title" in data:
                j["song"]["title"] = title(data["title"])
            if "rating" in data:
                if type(data["rating"]) is not int or data["rating"] not in (-1, 0, 1):
                    raise ValueError("Expected rating -1, 0 or 1")
                j["song"]["rating"] = data["rating"]
            if "workspace" in data:
                if not any(w["id"] == data["workspace"] for w in self.collections()["workspaces"]):
                    raise ValueError("Unknown workspace")
                j["song"]["workspace"] = data["workspace"]
            for k in ("caption", "lyrics"):
                if k in data:
                    if not j["options"].get("upload"):
                        raise ValueError("Only uploaded songs allow changes to text")
                    j["options"][k] = clean_text(data[k], k)
            if ("caption" in data or "lyrics" in data) and len(j["options"].get("caption") or "") + len(
                j["options"].get("lyrics") or ""
            ) > 4096:
                raise ValueError("Text exceeds 4096 characters")
            if (j["song"], j["options"]) != original:
                self.save(j)
            return self.public(j)["song"]

    def collections(self, data=None):
        with self.lock:
            groups = self.read("library", json.loads(encode(DEFAULT_LIBRARY)))
            if data is None:
                return groups
            action, _, kind = clean_text(data.get("action", ""), "action").partition("_")
            if kind not in ("song", "playlist", "workspace"):
                raise ValueError("Unknown collection")
            group = groups["playlists" if kind == "song" else kind + "s"]
            target = next((p for p in group if p["id"] == data.get("id")), None)
            if kind == "song" and target and action in ("add", "remove"):
                sid = self.get(data.get("song"))["id"]
                if (sid in target["songs"]) == (action == "add"):
                    return groups
                if action == "add":
                    target["songs"].append(sid)
                else:
                    target["songs"].remove(sid)
            elif kind != "song" and action == "create":
                group.append(
                    dict(
                        id=uuid4().hex[:12],
                        name=title(data.get("name")),
                        **({"songs": []} if kind == "playlist" else {}),
                    )
                )
            elif kind != "song" and action == "rename" and target:
                target["name"] = title(data.get("name"))
            elif kind != "song" and action == "delete" and target and target["id"] != "default":
                group.remove(target)
                if kind == "workspace":
                    # Moving songs and deleting their workspace must succeed together.
                    with self.db:
                        for j in self.all():
                            if j["song"]["workspace"] == target["id"]:
                                j["song"]["workspace"] = "default"
                                # Group cleanup should not promote older tracks to newest.
                                self._write(j, (), None, updated=j["updated"])
                        self.db.execute("INSERT OR REPLACE INTO kv VALUES(?,?)", ("library", encode(groups)))
                    return groups
            else:
                raise ValueError("Unknown or protected collection")
            return self.write("library", groups)

    def prompts(self, data=None):
        with self.lock:
            items = self.read("prompts", [])
            if data is None:
                return {"prompts": items}
            action = data.get("action")
            item = next((p for p in items if p["id"] == data.get("id")), None)
            if action == "save":
                item = dict(
                    id=uuid4().hex[:12],
                    created=time.time(),
                    caption="",
                    lyrics="",
                    name="",
                    language="",
                    style="",
                    family="",
                )
                items.insert(0, item)
            elif not item or action not in ("update", "delete"):
                raise ValueError("Unknown saved prompt or action")
            if action == "delete":
                items.remove(item)
            else:
                for k in ("name", "caption", "lyrics", "language", "style", "family"):
                    if k in data:
                        item[k] = clean_text(data[k], k)
                if not item["caption"] or len(item["caption"] + item["lyrics"]) > 4096:
                    raise ValueError("Description required. Combined text limit is 4096 characters.")
                item["name"] = item["name"] or item["caption"][:60]
                if action == "save":
                    duplicate = next(
                        (p for p in items[1:] if same_prompt(p, item)),
                        None,
                    )
                    if duplicate:
                        return duplicate
            self.write("prompts", items)
            return item

    def verify(self, job, *, scan_audio=True):
        """Read-only validation before restoring a recording or accepting a final checkpoint."""
        path = self.directory(job["id"])
        pcm = path / "audio.f32"
        if not job["samples"] and not job.get("checkpoint") and not pcm.exists():
            # A pause before admission has no worker and no recording yet.
            return
        if pcm.is_symlink() or not pcm.is_file() or pcm.stat().st_size != job["samples"] * 8:
            raise ValueError("Stored PCM length does not match the saved cursor. Original files preserved.")
        ck = job.get("checkpoint")
        if not ck:
            return
        import numpy as np

        if not isinstance(ck, str) or not re.fullmatch(r"compute-[0-9a-f]{32}\.npz|state\.npz", ck):
            raise ValueError("Unexpected checkpoint filename")
        if (path / ck).is_symlink():
            raise ValueError("Checkpoint must belong to this session")

        def matrix(values, width, name):
            if (
                values.ndim != 2
                or values.shape[1] != width
                or values.dtype.kind != "f"
                or not np.isfinite(values).all()
            ):
                raise ValueError(f"Invalid {name} in checkpoint")
            return values

        try:
            with np.load(path / ck, allow_pickle=False) as arr:
                meta = json.loads(arr["metadata"].item())
                if (
                    type(meta["committed"]) is not int
                    or meta["committed"] != job["samples"]
                    or meta["id"] != job["id"]
                ):
                    raise ValueError("Checkpoint does not match session")
                if ck != "state.npz" and meta.get("attempt") != ck[8:-4]:
                    raise ValueError("Checkpoint does not match its generation attempt")
                if meta["state"] is not None and not isinstance(meta["state"], dict):
                    raise ValueError("Invalid checkpoint state")
                matrix(arr["pending"], 2, "pending audio")
                latent = matrix(arr["latent"], 128, "latent")
                first = None
                if "first_packet_latent" in arr.files:
                    first = matrix(arr["first_packet_latent"], 128, "first packet")
                if not len(latent) and job["samples"] and not job["options"].get("upload"):
                    if first is None:
                        window = path / "window.npy"
                        if window.is_symlink():
                            raise ValueError("First packet must belong to this session")
                        first = matrix(np.load(window, allow_pickle=False), 128, "first packet")
                    # The decoder may publish part of the next frame. The engine
                    # stores only whole first-packet frames for editable cuts.
                    if len(first) < job["samples"] // 1920:
                        raise ValueError("First packet does not cover committed frames")
                elif not job["options"].get("upload") and len(latent) * 1920 < job["samples"]:
                    raise ValueError("Latent checkpoint does not cover committed audio")
            if scan_audio:
                with pcm.open("rb") as stream:
                    while block := stream.read(1 << 20):
                        if not np.isfinite(np.frombuffer(block, dtype="<f4")).all():
                            raise ValueError("Non-finite PCM in stored recording")
            return meta
        except (
            OSError,
            KeyError,
            TypeError,
            AttributeError,
            EOFError,
            IndexError,
            BadZipFile,
            ValueError,
            OverflowError,
            RecursionError,
        ) as exc:
            raise ValueError(f"Invalid checkpoint {ck}: {exc}") from exc
