"""Offline regression checks for the dedicated YuE2 generation environment."""
import io
import os
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from app.yue2_app import check_generation as check
from app.yue2_app import yue2_models


class GenerationPreflight(unittest.TestCase):
    def test_generation_requirements_follow_the_studio_versions_without_platform_wheels(self):
        root = Path(__file__).resolve().parents[1]

        def requirements(name):
            return {s for s in (root / name).read_text(encoding="utf-8").splitlines()
                    if s and not s.startswith("#")}

        deps = requirements("requirements-generation.txt")
        self.assertLessEqual(deps, requirements("requirements-unified.txt"))
        self.assertEqual({line.split("==")[0] for line in deps},
                         {"numpy", "transformers", "huggingface-hub", "safetensors",
                          "tiktoken", "soundfile", "accelerate"})

    def run_check(self, args, **kwargs):
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, {}), redirect_stdout(out), redirect_stderr(err), \
                patch.object(check, "check_imports", return_value=SimpleNamespace(__version__="test"),
                             **kwargs), patch.object(check, "check_device", return_value="BF16 OK") as gpu, \
                patch.object(check, "check_model") as model:
            status = check.main(args)
        return status, out.getvalue(), err.getvalue(), gpu, model

    def test_import_probe_needs_neither_gpu_nor_models(self):
        status, out, err, gpu, model = self.run_check(["--imports-only"])
        self.assertEqual((status, err), (0, ""))
        self.assertIn("FLAC OK", out)
        gpu.assert_not_called()
        model.assert_not_called()

    def test_missing_install_emits_a_focused_error(self):
        status, _, err, gpu, model = self.run_check([], side_effect=ImportError("tiktoken"))
        self.assertEqual(status, 1)
        self.assertIn("requirements-generation.txt", err)
        self.assertIn("tiktoken", err)
        self.assertNotIn("Traceback", err)
        gpu.assert_not_called()
        model.assert_not_called()

    def test_model_check_is_optional_and_targets_only_the_requested_backbone(self):
        status, out, _, gpu, model = self.run_check([])
        self.assertEqual(status, 0)
        gpu.assert_called_once()
        self.assertNotIn("SHA-256", out)
        model.assert_not_called()
        status, out, _, gpu, model = self.run_check(["--model", yue2_models.TW])
        self.assertEqual(status, 0)
        model.assert_called_once_with(yue2_models.TW)
        self.assertIn(yue2_models.VAE, out)
        status, _, err, gpu, model = self.run_check(["--model", "not-a-backbone"])
        self.assertEqual(status, 1)
        self.assertIn("底模名称", err)
        gpu.assert_not_called()
        model.assert_not_called()

    def test_device_check_handles_hip_and_rejects_unavailable_or_broken_accelerators(self):
        cuda = Mock()
        cuda.is_available.return_value = True
        cuda.is_bf16_supported.return_value = True
        cuda.get_device_name.return_value = "test GPU"
        cuda.mem_get_info.return_value = (2**30, 2**31)
        torch = SimpleNamespace(cuda=cuda, version=SimpleNamespace(hip="test"), bfloat16=None,
                                ones=lambda size, **_: np.ones(size))
        self.assertIn("ROCm/HIP test", check.check_device(torch))
        torch.version = SimpleNamespace(cuda="test")
        self.assertIn("CUDA test", check.check_device(torch))
        torch.ones = lambda size, **_: np.zeros(size)
        with self.assertRaisesRegex(RuntimeError, "矩阵乘法"):
            check.check_device(torch)
        cuda.is_bf16_supported.return_value = False
        with self.assertRaisesRegex(RuntimeError, "BF16"):
            check.check_device(torch)
        cuda.is_available.return_value = False
        with self.assertRaisesRegex(RuntimeError, "CUDA/HIP"):
            check.check_device(torch)
