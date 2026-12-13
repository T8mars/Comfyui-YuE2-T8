"""Audio snapshots, covers, transcription and score export."""

from __future__ import annotations

import filecmp
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from .assets import NO_WINDOW, RUNTIME
from .exports import ExportAsset
from .prompts import clean_text
from .store import TERMINAL, encode


def sheet_root():
    return Path(os.getenv("AMF_SHEETSAGE2", RUNTIME / "sheetsage2")).expanduser().resolve()


def convert_score(abc, kind):
    if not isinstance(abc, str) or not abc.strip():
        raise ValueError("No score. Generate a score or transcribe the song first.")
    if kind == "abc":
        return (abc.strip() + "\n").encode()
    if re.search(r"(?im)^\s*(?:%%|I:\s*)abc-include", abc):
        raise ValueError("External ABC includes are not supported")
    name = {"midi": "abc2midi", "musicxml": "abc2xml"}[kind]
    exe = os.environ.get("ACEMUSIC_" + name.upper()) or shutil.which(name)
    notation = RUNTIME / "notation" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not exe and not notation.exists():
        raise FileNotFoundError(f"Run python setup.py --notation, install {name} or set ACEMUSIC_{name.upper()}")
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "song.abc"
        dst = Path(tmp) / "song.mid"
        src.write_text(abc + "\n", encoding="utf-8")
        if not exe:
            dst = dst.with_suffix(".mid" if kind == "midi" else ".musicxml")
            cmd = [str(notation), str(Path(__file__).with_name("notation.py")), str(src), kind, str(dst)]
        else:
            cmd = ([sys.executable] if str(exe).endswith(".py") else []) + [exe, str(src)]
        if exe and kind == "midi":
            cmd += ["-o", str(dst)]
        result = subprocess.run(
            cmd,
            cwd=tmp,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=60,
            creationflags=NO_WINDOW,
            env=dict(os.environ, PYTHONIOENCODING="utf-8"),
        )
        msg = (result.stderr + (result.stdout if kind == "midi" else b"")).decode(errors="replace")
        if result.returncode or re.search(r"(?mi)^[- ]*(conversion )?error", msg):
            raise ValueError(f"{name} failed: {msg[:400]}")
        out = dst.read_bytes() if kind == "midi" or not exe else result.stdout
        if not (
            out.startswith(b"MThd") if kind == "midi" else b"<score-partwise" in out or b"<score-timewise" in out
        ):
            raise ValueError(f"{name} produced no valid score")
        return out


class Media:
    @contextmanager
    def media(self):
        with self.media_lock:
            with self.lock:
                e = self.open_engine()
                self.busy_media += 1
            try:
                yield e
            finally:
                with self.lock:
                    self.busy_media -= 1

    def import_audio(self, content, name="reference.wav", workspace="default", caption="", lyrics=""):
        if not content or len(content) > 300_000_000:
            raise ValueError("Upload must contain 1–300,000,000 bytes")
        return self._import_recording(content, name, workspace, caption, lyrics)

    def _import_recording(self, content, name, workspace, caption, lyrics):
        self.store.check_workspace(workspace)
        caption, lyrics = clean_text(caption, "caption"), clean_text(lyrics, "lyrics")
        if len(caption) + len(lyrics) > 4096:
            raise ValueError("Expected caption and lyrics of at most 4096 characters combined")
        name = Path(str(name)).name[:250] or "reference.wav"
        sid = uuid4().hex
        folder = self.store.directory(sid)
        folder.mkdir()
        path = folder / "upload"
        try:
            path.write_bytes(content)
            with self.media() as e:
                response = e.call("upload", dict(id=sid, name=name))
            options = response["options"]
            if caption:
                options["caption"] = caption
            if lyrics:
                options["lyrics"] = lyrics
            if len(options["caption"] + options["lyrics"]) > 4096:
                raise ValueError("Combined text exceeds 4096 characters")
            if response["samples"] <= 0 or (folder / "audio.f32").stat().st_size != response["samples"] * 8:
                raise ValueError("Decoded audio is empty or incomplete")
            with self.lock:
                self.store.check_workspace(workspace)
                job = self.store.new(options, {"workspace": workspace}, {}, sid=sid)
                job["song"]["title"] = response.get("title") or name
                job["audio_hash"] = hashlib.sha256(content).hexdigest()
                self.store.save(
                    job, [dict(event="audio", start=0, end=response["samples"], sample_rate=48000)], "complete"
                )
        except Exception:
            # Only this unpublished upload's temporary files belong to us.
            (folder / "audio.f32").unlink(missing_ok=True)
            path.unlink(missing_ok=True)
            if not any(folder.iterdir()):
                folder.rmdir()
            raise
        finally:
            path.unlink(missing_ok=True)
        return self.store.public(job)

    def reference_audio(self, content):
        # Re-queuing a graph with the same native AUDIO input must not fill the library
        # with duplicates. Explicit API imports remain independent songs.
        # Float32 uses twice the original PCM16 storage, plus a 58-byte WAV header.
        if not content or len(content) > 600_000_058:
            raise ValueError("Invalid native audio size")
        digest = hashlib.sha256(content).hexdigest()
        cache = "node-reference:" + digest
        with self.media_lock:
            sid = self.store.read(cache)
            if sid:
                try:
                    j = self.store.get(sid)
                    if (
                        j.get("audio_hash") == digest
                        and j["status"] == "complete"
                        and j["song"]["workspace"] == "default"
                        and not j["options"].get("lyrics")
                        and self.store._has_recording(j, False)
                    ):
                        return sid
                except (KeyError, ValueError):
                    pass
            sid = self._import_recording(content, "reference.wav", "default", "", "")["id"]
            self.store.write(cache, sid)
            return sid

    def sheet_status(self, folder=None):
        expected = sheet_root()
        if folder and Path(folder).expanduser().resolve() != expected:
            raise ValueError("Only the local folder configured with AMF_SHEETSAGE2 can be executed")
        if not expected.is_dir():
            return dict(ready=False, folder=str(expected), device="", error="Install SheetSage2 first")
        with self.media() as e:
            return e.call("cover_check", dict(folder=str(expected)))

    @staticmethod
    def _score_data(job):
        return dict(
            seconds=job["samples"] / 48000,
            abc=job["abc"],
            source=job.get("score_source", "song"),
            warnings=job.get("warnings", []),
            transcribe_seconds=job.get("transcribe_seconds", 0),
            load_seconds=job.get("score_load_seconds", 0),
        )

    def score(self, sid):
        job = self.store.get(sid)
        if job.get("abc"):
            return self._score_data(job)
        if job["status"] not in ("complete", "stopped") or not job["samples"]:
            raise ValueError("Wait for the song to finish before transcription")
        if not self.store._has_recording(job, False):
            raise ValueError("Stored PCM is missing or incomplete. Restore the recording before transcription.")
        if not self.sheet_status().get("ready"):
            raise RuntimeError("Install SheetSage2 first")
        root = sheet_root()
        versions = [
            (str(f.relative_to(root)), f.stat().st_size, f.stat().st_mtime_ns)
            for sub in ("MERT-v2-FullSong", "SheetSage2")
            for f in sorted((root / sub).rglob("*"))
            if f.is_file() and f.suffix in (".safetensors", ".pt", ".bin", ".ckpt", ".json")
        ]
        identity = job.get("audio_hash", sid) + encode(versions)
        cache = "transcription:" + hashlib.sha256(identity.encode()).hexdigest()
        with self.media() as e:
            result = self.store.read(cache)
            if not result or not (result.get("abc") or "").split("</abc>")[0].strip():
                result = e.call(
                    "score", dict(id=sid, samples=job["samples"], checkpoint=job["checkpoint"], folder=str(root))
                )
                if not (result.get("abc") or "").split("</abc>")[0].strip():
                    raise ValueError("Transcription produced no usable ABC score")
                self.store.write(cache, result)
            with self.lock:
                job = self.store.get(sid)
                if not job.get("abc"):
                    job.update(
                        score_source=result["source"],
                        transcribe_seconds=result.get("transcribe_seconds", 0),
                        score_load_seconds=result.get("load_seconds", 0),
                    )
                    self.store.save(
                        job,
                        [
                            dict(event="abc", text=result["abc"]),
                            dict(
                                event="stage_end",
                                stage="abc",
                                reason="transcribed",
                                seconds=job["transcribe_seconds"],
                            ),
                            *(dict(event="warning", message=str(w)) for w in result.get("warnings", [])),
                        ],
                    )
        return self._score_data(job)

    def _audio_cache(self, job, path, kind):
        sid, count = job["id"], job["samples"]
        source = path.parent / "audio.f32"

        def cache(file):
            return f"audio-cache:{sid}:{file.name}"

        def stamp(file):
            st = file.stat()
            return [st.st_size, st.st_mtime_ns]

        def valid(file):
            size = file.stat().st_size
            if kind == "track":
                return size == count * 8
            with file.open("rb") as f:
                head = f.read(12)
            if kind == "wav":
                return size == count * 6 + 44 and head[:4] == b"RIFF" and head[8:] == b"WAVE"
            if kind == "flac":
                return size > 42 and head.startswith(b"fLaC")
            return size > 24 and (head.startswith(b"ID3") or head[0] == 255 and head[1] & 224 == 224)

        with self.media_lock:
            original = stamp(source) if source.is_file() else None
            if not original or original[0] != count * 8:
                raise ValueError("Stored PCM length does not match the saved cursor. Original files preserved.")
            # Windows readers may still hold the previous master or a truncated cache.
            alternate = path.with_name(f"{path.stem}-{original[1]}{path.suffix}")
            for candidate in (path, alternate):
                if (
                    candidate.is_file()
                    and self.store.read(cache(candidate)) == [original, stamp(candidate)]
                    and valid(candidate)
                ):
                    return candidate
            temp = path.with_name(uuid4().hex + path.suffix)
            try:
                with self.media() as e:
                    data = dict(id=sid, samples=count, file=temp.name)
                    if kind == "track":
                        e.call("pcm", dict(data, start=0, end=count, track=True))
                    else:
                        e.call("export", dict(data, format=kind))
                if not valid(temp) or original != stamp(source):
                    raise ValueError("Incomplete audio export or source changed during export")
                try:
                    if path.is_file() and not valid(path):
                        path.replace(path.with_name(path.name + ".bad-" + uuid4().hex))
                    temp.replace(path)
                except PermissionError:
                    if not path.is_file():
                        raise
                    path = alternate
                    if not path.is_file() or not filecmp.cmp(temp, path, shallow=False):
                        temp.replace(path)
                self.store.write(cache(path), [original, stamp(path)])
                return path
            finally:
                temp.unlink(missing_ok=True)

    def playback(self, sid, start, end, mix="preview", *, bounded=True):
        j = self.store.get(sid)
        if not (0 <= start <= end <= j["samples"]) or (bounded and end - start > 32 * 48000):
            raise ValueError("PCM request exceeds the committed range")
        if mix not in ("preview", "track"):
            raise ValueError("Use preview or track")
        folder = self.store.directory(sid)
        path = folder / "audio.f32"
        if mix == "track":
            if j["status"] not in TERMINAL or not j["samples"]:
                raise ValueError("Listening master requires a finished or paused song")
            path = folder / f"track-{j['samples']}.f32"
            path = self._audio_cache(j, path, "track")
        with path.open("rb") as f:
            f.seek(start * 8)
            data = f.read((end - start) * 8)
        if len(data) != (end - start) * 8:
            raise ValueError("Incomplete PCM in stored session")
        return data

    def artwork(self, sid, data=None):
        from PIL import Image, ImageOps

        def readable(path):
            try:
                with Image.open(path) as image:
                    if image.format != "PNG" or max(image.size) > 8192:
                        return False
                    image.load()
                return True
            except (ValueError, OSError, SyntaxError, Image.DecompressionBombError):
                return False

        folder = self.store.directory(sid)
        j = self.store.get(sid)
        if data is not None:
            import io

            if len(data) > 24_000_000:
                raise ValueError("Image exceeds 24 MB")
            try:
                with Image.open(io.BytesIO(data)) as img:
                    if img.format not in ("PNG", "JPEG", "WEBP") or max(img.size) > 8192:
                        raise ValueError("Choose PNG, JPEG or WebP up to 8192 pixels per dimension")
                    picture = ImageOps.exif_transpose(img).convert("RGB")
                    picture.info.clear()
            except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
                raise ValueError("Invalid cover image") from exc
            target = folder / ("cover-" + uuid4().hex + ".png")
            try:
                picture.save(target)
                with self.lock:
                    j = self.store.get(sid)
                    previous = j.get("artwork") or ""
                    if re.fullmatch(r"cover-[0-9a-f]{32}\.png", previous):
                        old = folder / previous
                        if old.is_file() and filecmp.cmp(old, target, shallow=False):
                            target.unlink()
                            return self.store.public(j)["song"]
                    j["artwork"] = target.name
                    self.store.save(j)
            except Exception:
                target.unlink(missing_ok=True)
                raise
            return self.store.public(j)["song"]
        if j.get("artwork"):
            if re.fullmatch(r"cover-[0-9a-f]{32}\.png", j["artwork"]) and readable(folder / j["artwork"]):
                return folder / j["artwork"]
            logging.getLogger(__name__).warning("Cannot read custom cover for %s. Using generated artwork.", sid)
        count = j["samples"] if j["status"] in TERMINAL else 0
        path = folder / f"cover-{count}.png"
        with self.media_lock:
            if not readable(path):
                temp = folder / (uuid4().hex + ".png")
                try:
                    with self.media() as e:
                        e.call("cover", dict(id=sid, samples=count, seed=j["options"].get("seed"), file=temp.name))
                    if not readable(temp):
                        raise ValueError("Could not generate a valid PNG cover")
                    if path.is_file():
                        path.replace(path.with_name(path.name + ".bad-" + uuid4().hex))
                    temp.replace(path)
                finally:
                    temp.unlink(missing_ok=True)
        return path

    def export_asset(self, sid, kind, *, metadata=False):
        """Read the selected session once, before any asynchronous conversion or file copy."""
        if kind not in ("flac", "mp3", "wav", "abc", "musicxml", "midi", "json"):
            raise ValueError("Unknown export type")
        j = self.store.get(sid)
        suffix = ".mid" if kind == "midi" else "." + kind
        details = None
        if metadata or kind == "json":
            details = json.dumps(j, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
        if kind == "json":
            return ExportAsset(suffix, details)
        if kind in ("wav", "flac", "mp3"):
            if not j["samples"] or j["status"] not in TERMINAL:
                raise ValueError("No finished or paused audio is available")
            target = self.store.directory(sid) / f"song-{j['samples']}{suffix}"
            content = self._audio_cache(j, target, kind)
        else:
            content = convert_score(j.get("abc"), kind)
        return ExportAsset(suffix, content, details)

    def export(self, sid, kind):
        """Path-based Python API. Keep paths stable even for a reader that opens the file later."""
        asset = self.export_asset(sid, kind)
        if isinstance(asset.content, Path):
            return asset.content
        data = asset.content
        folder = self.store.directory(sid)
        digest = hashlib.sha256(data).hexdigest()[:24]
        target = folder / f"song-{digest}{asset.suffix}"
        with self.media_lock:
            if target.is_file() and target.read_bytes() == data:
                return target
            temp = folder / (uuid4().hex + asset.suffix)
            try:
                temp.write_bytes(data)
                temp.replace(target)
            finally:
                temp.unlink(missing_ok=True)
            return target
