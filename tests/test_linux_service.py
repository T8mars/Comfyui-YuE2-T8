"""Isolated Linux launch checks. No model weights or GPU required."""
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

import client
from app.yue2_app import config, workflow_worker


class LinuxRuntime(unittest.TestCase):
    def test_uninstalled_linux_has_actionable_error(self):
        with tempfile.TemporaryDirectory() as name, patch.object(client, "LINUX", True), \
                patch.object(client, "SERVICE_CONFIGURED", False), patch.object(client, "find_root", return_value=Path(name)), \
                patch.object(client, "request", side_effect=OSError), patch.object(client.subprocess, "Popen") as spawn:
            with self.assertRaisesRegex(RuntimeError, "YUE2_SERVICE") as error:
                client.ensure_service()
            self.assertNotIn(".bat", str(error.exception))
            self.assertIn("requirements-generation.txt", str(error.exception))
            spawn.assert_not_called()

    def test_failed_linux_start_suggests_preflight_and_keeps_log_location(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            python = root / "runtime/bin/python"
            python.parent.mkdir(parents=True)
            python.write_bytes(b"test")
            python.chmod(0o755)
            with patch.object(client, "LINUX", True), patch.object(client, "SERVICE_CONFIGURED", False), \
                    patch.object(client, "find_root", return_value=root), patch.object(client, "request", side_effect=OSError), \
                    patch.object(client.subprocess, "Popen") as spawn:
                spawn.return_value.poll.return_value = 1
                with self.assertRaisesRegex(RuntimeError, "service.stderr.log") as error:
                    client.ensure_service()
            self.assertIn("runtime/bin/python -m app.yue2_app.check_generation", str(error.exception))

    def test_client_and_cover_use_same_runtime(self):
        with tempfile.TemporaryDirectory() as name, patch.object(config, "LINUX", True), \
                patch.object(client, "LINUX", True), patch.object(client, "SERVICE_CONFIGURED", False):
            root = Path(name).resolve()
            exe = root / "runtime/bin/python"
            exe.parent.mkdir(parents=True)
            exe.write_bytes(b"fixture")
            exe.chmod(0o755)
            self.assertEqual(workflow_worker.runtime_python(root), exe)
            health = {"ok": True, "version": client.__version__, "root": str(root)}
            with patch.object(client, "find_root", return_value=root), \
                    patch.object(client, "request", side_effect=[OSError, health]), \
                    patch.object(client.subprocess, "Popen") as spawn:
                self.assertEqual(client.ensure_service(), health)
                self.assertEqual(spawn.call_args.args[0][0], str(exe))
            with patch.object(config, "LINUX", False):
                self.assertEqual(config.runtime_python(root), root / "runtime/python.exe")

    @unittest.skipUnless(sys.platform.startswith("linux"), "real Linux venv and service")
    def test_linux_venv_service_health(self):
        import venv
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            venv.EnvBuilder(symlinks=True, system_site_packages=True).create(root / "runtime")
            python = config.runtime_python(root)
            self.assertTrue(python.is_symlink())
            self.assertTrue(config.runtime_ready(root)["core_python"])
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            env = dict(os.environ, YUE2_HOME=str(root), CUDA_VISIBLE_DEVICES="-1")
            with subprocess.Popen([str(python), "-m", "app.yue2_app.service", "--port", str(port)],
                                  env=env, cwd=Path(__file__).resolve().parents[1]) as process:
                try:
                    deadline = time.monotonic() + 20
                    while not (root / "server.json").is_file():
                        self.assertIsNone(process.poll())
                        self.assertLess(time.monotonic(), deadline)
                        time.sleep(0.1)
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=10) as response:
                        health = json.load(response)
                    self.assertEqual(health["root"], str(root))
                    self.assertTrue(health["ready"]["core_python"])
                    self.assertFalse(health["ready"]["capabilities"]["generation"])
                finally:
                    if process.poll() is None:
                        process.send_signal(signal.SIGINT)
                        try:
                            process.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            process.kill()
