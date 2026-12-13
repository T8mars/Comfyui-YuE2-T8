"""Publish one native ComfyUI export and its optional JSON companion."""

from __future__ import annotations

from dataclasses import dataclass
import errno
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
import unicodedata


@dataclass(frozen=True)
class ExportAsset:
    suffix: str
    content: Path | bytes
    metadata: bytes | None = None


def filename(prefix, sid, token, suffix):
    base = unicodedata.normalize("NFC", prefix.strip())
    base = re.sub(r"[^\w.-]", "_", base).lstrip(".")[:64] or "ACE"
    # Windows checks the part before the first dot for reserved device names.
    if re.match(r"^(?:con|prn|aux|nul|com[1-9¹²³]|lpt[1-9¹²³])\.", base, re.I):
        base = "_" + base
    stem = f"_{sid}_{token}"
    # Allow enough room for the longer of the two suffixes on byte-limited volumes.
    limit = 255 - len(stem) - max(len(suffix), len(".json"))
    base = base.encode("utf-8")[:limit].decode("utf-8", errors="ignore")
    return base + stem + suffix


def _stage(content, temp, interrupt):
    with temp.open("xb") as dst:
        if isinstance(content, bytes):
            expected = len(content)
            dst.write(content)
        else:
            with content.open("rb") as src:
                initial = os.fstat(src.fileno())
                expected = initial.st_size
                while block := src.read(1 << 20):
                    if interrupt:
                        interrupt()
                    dst.write(block)
                final = os.fstat(src.fileno())
                if initial.st_mtime_ns != final.st_mtime_ns or final.st_size != expected:
                    raise OSError("Source changed during ACE export")
        if not expected or dst.tell() != expected:
            raise OSError("Incomplete ACE export")


def _publish(temp, output):
    # Both operations fail on existing files. POSIX rename would overwrite them.
    if os.name == "nt":
        temp.rename(output)
        return
    try:
        os.link(temp, output)
    except OSError as exc:
        if exc.errno not in (errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS):
            raise
        # Some removable or network volumes do not implement hard links.
        with temp.open("rb") as src:
            dst = output.open("xb")
            try:
                with dst:
                    shutil.copyfileobj(src, dst)
                    if dst.tell() != temp.stat().st_size:
                        raise OSError("Incomplete ACE export")
            except BaseException:
                output.unlink(missing_ok=True)
                raise


def publish_export(directory, prefix, sid, token, asset, interrupt=None):
    target = directory / filename(prefix, sid, token, asset.suffix)
    outputs = [(asset.content, target)]
    if asset.metadata is not None:
        outputs.append((asset.metadata, target.with_suffix(".json")))
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory, prefix=".amf-") as temp:
        pending = []
        for index, (content, output) in enumerate(outputs):
            if output.exists():
                raise FileExistsError(errno.EEXIST, "Export already exists", str(output))
            part = Path(temp) / str(index)
            _stage(content, part, interrupt)
            pending.append((part, output))
        if interrupt:
            interrupt()
        # A watcher seeing the main file can immediately read its companion.
        created = []
        try:
            for part, output in reversed(pending):
                _publish(part, output)
                created.append(output)
        except BaseException:
            for output in created:
                output.unlink(missing_ok=True)
            raise
    return target
