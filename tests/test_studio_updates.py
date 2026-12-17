"""Tests for the separate Studio release channel and code-only packages."""
import hashlib
import io
import json
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from app.yue2_app import service, studio_updates as studio, updater


def release(version="2.3.1", data=b"ok"):
    tag = f"studio-v{version}"
    name = f"T8MusicStudio-v{version}-Update.zip"
    return dict(tag_name=tag, draft=False, prerelease=False, assets=[{
        "name": name, "state": "uploaded", "size": len(data),
        "browser_download_url": f"https://github.com/{updater.REPOSITORY}/releases/download/{tag}/{name}",
        "digest": "sha256:" + hashlib.sha256(data).hexdigest(),
    }])


def package(extra=None, corrupt=False):
    buf = io.BytesIO()
    files = {"app/yue2_app/__init__.py": b'__version__ = "2.3.1"',
             "app/yue2_app/service.py": b"service", "scripts/studio_upgrade.py": b"upgrade",
             "app/web/index.html": b"index", "app/web/app.js": b"app", **(extra or {})}
    digests = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    if corrupt:
        digests["app/web/app.js"] = "0" * 64
    files["studio-files.json"] = json.dumps({"version": "2.3.1", "files": digests}).encode()
    with zipfile.ZipFile(buf, "w") as stream:
        for name, content in files.items():
            stream.writestr(studio.FOLDER + "/" + name, content)
    return buf.getvalue()


class StudioUpdates(unittest.TestCase):
    def setUp(self):
        cache = patch.object(studio, "_cached", None)
        cache.start()
        self.addCleanup(cache.stop)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for name in ("runtime/python.exe", "scripts/apply_update.py"):
            path = self.root / name
            path.parent.mkdir()
            path.touch()

    def test_selects_newest_stable_only_and_caches(self):
        rows = [dict(release(), tag_name="v9.9.9"), release("2.9.1"),
                dict(release("3.0.0"), prerelease=True), dict(release("4.0.0"), draft=True),
                release("2.10.0"), dict(release(), tag_name="studio-v2.11.0-rc.1")]
        with patch.object(updater, "_read_url", return_value=json.dumps(rows).encode()) as read:
            info, manifest = updater.check_update("2.9.1")
            self.assertEqual(manifest["version"], "2.10.0")
            self.assertTrue(info["update_available"])
            self.assertFalse(updater.check_update("2.10.0")[0]["update_available"])
            self.assertFalse(updater.check_update("2.10.1")[0]["update_available"])
            self.assertEqual(read.call_count, 1)
            updater.check_update("2.9.1", refresh=True)
            self.assertEqual(read.call_count, 2)

    def test_rejects_wrong_or_unverified_assets(self):
        for key, value in [("name", "node-code.zip"), ("state", "open"), ("size", 0),
                           ("size", updater.MAX_ARCHIVE_BYTES + 1), ("digest", None),
                           ("browser_download_url", "https://github.com/other/repo")]:
            row = release()
            row["assets"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                studio.select_release([row])

    def test_no_fallback_or_downgrade(self):
        with self.assertRaises(ValueError):
            studio.select_release([dict(release(), tag_name="v1.7.0")])
        with patch.object(updater, "_read_url", return_value=json.dumps([release()]).encode()) as read:
            for current, expected in [("2.3.0", "2.3.2"), ("2.3.0", ""), ("2.3.1", "2.3.1")]:
                with self.assertRaises(ValueError):
                    studio.prepare(self.root, current, expected)
            self.assertEqual(read.call_count, 3)

    def test_unpack_rejects_illegal_and_overlapping_paths(self):
        for name in ("../escape", "app/../../out", "app\\escape", "app/CON", "app/foo.",
                     "app/file:stream", "app/web/APP.js", "userdata/config", "models/test"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                studio.unpack(io.BytesIO(package({name: b"bad"})), self.root / "unpacked", "2.3.1")
            self.assertFalse((self.root / "unpacked").exists())

    def test_corrupt_archive_or_file_never_staged(self):
        for outer, data in [(b"ok", b"no"), (package(corrupt=True), package(corrupt=True)), (b"xx", b"xx")]:
            with patch.object(updater, "_read_url", side_effect=[json.dumps([release(data=outer)]), data]):
                with self.assertRaises(ValueError):
                    studio.prepare(self.root, "2.3.0", "2.3.1")
                self.assertEqual(list((self.root / "cache/updates").iterdir()), [])

    def test_valid_stage_and_detached_command(self):
        data = package()
        with patch.object(updater, "_read_url", side_effect=[json.dumps([release(data=data)]), data]):
            staged = updater.prepare_update(self.root, "2.3.0", "2.3.1")
        self.assertEqual((Path(staged["source"]) / "app/web/app.js").read_bytes(), b"app")
        with patch.object(updater.subprocess, "Popen") as launch:
            with self.assertRaises(ValueError):
                updater.launch_update(self.root, staged, 101, "0.0.0.0", 8189)
            launch.assert_not_called()
            result = updater.launch_update(self.root, staged, 101, "127.0.0.1", 8189)
            self.assertIn("--online", launch.call_args.args[0])
            self.assertEqual(updater.update_status(self.root)["transaction_id"], result["transaction_id"])

    def test_real_queue_blocks_update(self):
        store = service.JobStore.__new__(service.JobStore)
        store.storage_lock = threading.RLock()
        store.lock = threading.RLock()
        store.updating = False
        with patch.object(service, "ROOT", self.root):
            for state in ("running", "queued"):
                store.jobs = {"1": {"status": state}}
                with self.assertRaisesRegex(ValueError, "任务正在运行"):
                    store.begin_update()
                self.assertFalse(store.updating)
            store.jobs = {}
            store.begin_update()
            self.assertTrue(store.updating)
            store.abort_update(ValueError("offline"))
            self.assertFalse(store.updating)
            store.assert_writable()
