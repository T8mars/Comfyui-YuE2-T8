"""Studio releases live alongside ComfyUI releases. Never follow /latest."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
import threading
import time
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath

from . import updater

RELEASES = f"https://api.github.com/repos/{updater.REPOSITORY}/releases?per_page=50"
PREFIX = "studio-v"
FOLDER = "T8MusicStudio-Update"
_lock = threading.Lock()
_cached = None
_checked_at = 0.0


def select_release(releases):
    if not isinstance(releases, list):
        raise ValueError("GitHub 工作室发布列表格式有误")
    candidates = []
    for row in releases:
        if not isinstance(row, dict) or row.get("draft") is not False or row.get("prerelease") is not False:
            continue
        tag = row.get("tag_name")
        if not isinstance(tag, str) or not tag.startswith(PREFIX):
            continue
        version = tag[len(PREFIX):]
        if not updater.VERSION_PATTERN.fullmatch(version) or updater.version_tuple(version)[0] < 2:
            continue
        candidates.append((updater.version_tuple(version), row))
    if not candidates:
        raise ValueError("未找到工作室正式版，请稍后重新检查")
    _, row = max(candidates, key=lambda entry: entry[0])
    tag = row["tag_name"]
    version = tag[len(PREFIX):]
    name = f"T8MusicStudio-v{version}-Update.zip"
    url = f"https://github.com/{updater.REPOSITORY}/releases/download/{tag}/{name}"
    assets = row.get("assets")
    found = [item for item in assets if isinstance(item, dict) and item.get("name") == name] if isinstance(assets, list) else []
    if len(found) != 1 or found[0].get("browser_download_url") != url or found[0].get("state") != "uploaded":
        raise ValueError("工作室更新附件尚未就绪，请稍后重试")
    asset = found[0]
    size = asset.get("size")
    if type(size) is not int or not 0 < size <= updater.MAX_ARCHIVE_BYTES:
        raise ValueError("工作室更新包大小异常")
    digest = asset.get("digest")
    if not isinstance(digest, str) or not re.fullmatch(r"sha256:[a-f0-9]{64}", digest):
        raise ValueError("工作室发布缺少可信的 SHA256 校验值")
    return {"channel": "studio", "version": version, "tag": tag, "asset": name, "download_url": url,
            "archive_root": FOLDER, "published_at": row.get("published_at"), "sha256": digest[7:], "size": size}


def check(current, *, refresh=False):
    global _cached, _checked_at
    with _lock:
        if refresh or not _cached or time.monotonic() - _checked_at > 900:
            try:
                info = json.loads(updater._read_url(RELEASES, 4 * 1024 * 1024))
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                raise ValueError("无法连接 GitHub，请检查网络或稍后重试") from exc
            _cached = select_release(info)
            _checked_at = time.monotonic()
        manifest = dict(_cached)
    return {**updater.public_update(manifest, current), "channel": "studio",
            "size": manifest["size"]}, manifest


def unpack(archive, directory, version):
    """Check the complete file list before extracting any file."""
    prefix = FOLDER + "/"
    with zipfile.ZipFile(archive) as z:
        entries = z.infolist()
        if len(entries) > updater.MAX_ARCHIVE_FILES or sum(i.file_size for i in entries) > updater.MAX_EXTRACTED_BYTES:
            raise ValueError("工作室更新包超出大小限制")
        seen = set()
        files = {}
        for item in entries:
            name = item.filename.removeprefix(prefix)
            parts = PurePosixPath(name).parts
            if (not item.filename.startswith(prefix) or not parts or name != "/".join(parts)
                    or name.casefold() in seen or any(p == ".." or p.endswith((".", " ")) or
                    PureWindowsPath(p).is_reserved() for p in parts)
                    or "\\" in name or ":" in name or item.is_dir() or item.flag_bits & 1
                    or (item.external_attr >> 16) & 0o170000 == 0o120000
                    or parts[0].casefold() in {"runtime", "models", "userdata", "cache", "uploads", "outputs", "logs"}):
                raise ValueError("工作室更新包包含不安全的文件路径")
            files[name] = item
            seen.add(name.casefold())
        required = {"studio-files.json", "app/yue2_app/__init__.py", "app/yue2_app/service.py",
                    "scripts/studio_upgrade.py", "app/web/index.html", "app/web/app.js"}
        if not required.issubset(files):
            raise ValueError("工作室更新包缺少必要文件")
        metadata = z.read(files.pop("studio-files.json"))
        manifest = json.loads(metadata)
        checksums = manifest.get("files") if isinstance(manifest, dict) else None
        if not isinstance(checksums, dict) or manifest.get("version") != version or set(checksums) != set(files):
            raise ValueError("工作室更新清单与发布版本或文件列表不匹配")
        directory.mkdir()
        (directory / "studio-files.json").write_bytes(metadata)
        for name, item in files.items():
            buf = z.read(item)
            if hashlib.sha256(buf).hexdigest() != checksums[name]:
                raise ValueError(f"工作室更新文件校验失败 {name}")
            target = directory / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(buf)
    marker = (directory / "app/yue2_app/__init__.py").read_text(encoding="utf-8-sig")
    if f'__version__ = "{version}"' not in marker:
        raise ValueError("工作室更新包内部版本不一致")


def prepare(root: Path, current: str, expected: str):
    info, manifest = check(current, refresh=True)
    if not info["update_available"]:
        raise ValueError("当前已是最新版本")
    if expected != manifest["version"]:
        raise ValueError("发布版本已变化，请重新检查并确认版本")
    root = root.resolve()
    if not (root / "runtime/python.exe").is_file() or not (root / "scripts/apply_update.py").is_file():
        raise ValueError("请在完整的 T8 音乐工作室安装目录中更新")
    staging = root / "cache" / "updates"
    if staging.resolve() != staging:
        raise ValueError("更新暂存目录不允许使用链接")
    staging.mkdir(parents=True, exist_ok=True)
    try:
        content = updater._read_url(manifest["download_url"], updater.MAX_ARCHIVE_BYTES)
    except OSError as exc:
        raise ValueError("无法下载工作室更新包，请检查网络后重试") from exc
    if len(content) != manifest["size"] or hashlib.sha256(content).hexdigest() != manifest["sha256"]:
        raise ValueError("工作室更新包 SHA256 校验失败，已停止安装")
    work = Path(tempfile.mkdtemp(prefix="studio-", dir=staging))
    source = work / FOLDER
    try:
        archive = work / manifest["asset"]
        archive.write_bytes(content)
        unpack(archive, source, expected)
        archive.unlink()
        return {**info, "source": str(source), "manifest": str(source / "studio-files.json")}
    except Exception as exc:
        shutil.rmtree(work, ignore_errors=True)
        if isinstance(exc, (zipfile.BadZipFile, RuntimeError)):
            raise ValueError("工作室更新包损坏，已停止安装") from exc
        raise
