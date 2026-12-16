"""No CUDA or downloads required. Exercise backbone boundaries with tiny stand-ins."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.yue2_app import artifacts, config, core_worker, yue2_models as ym
from app.yue2_app.yue2_trainer import training_config

FTW = {"yue2_model": ym.FTW}


class BackboneTests(unittest.TestCase):
    def test_request_and_training_defaults(self):
        self.assertEqual(ym.selected({}), ym.DEFAULT)
        self.assertNotIn("yue2_model", training_config({}))
        self.assertEqual(training_config(FTW)["yue2_model"], ym.FTW)
        for invalid in (None, 1, [], "", "YuE2-RS-FTW-4.6B", "../YuE2-3B"):
            with self.assertRaises(ValueError):
                ym.selected({"yue2_model": invalid})

    def test_standalone_generation_and_bad_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = root / "models"
            for name in (ym.FTW, ym.VAE):
                d = models / name
                d.mkdir(parents=True)
                for file in ("config.json", "model.safetensors", "qwen.tiktoken",
                             "modeling_vae.py", "yue2_generation_config.json"):
                    (d / file).write_bytes(b"v2")
            for file in ("runtime/python.exe", "vendor/yue2/__init__.py", "vendor/yue2/pipeline.py"):
                dest = root / file
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(b"mock")
            digest = hashlib.sha256(b"v2").hexdigest()
            identity = {"size": 2, "sha256": digest}
            with (patch.dict(ym.CONFIG, {ym.VAE: digest, ym.FTW: digest}),
                  patch.object(ym, "VOCAB", digest), patch.object(ym, "PRESET", digest),
                  patch.dict(ym.FTW_PIN, identity), patch.dict(ym.PINNED_MODELS[ym.VAE], identity)):
                status = config.runtime_ready(root)
                self.assertTrue(status["capabilities"]["generation"])
                self.assertFalse(status["capabilities"]["transcription"])
                self.assertTrue(status["yue2_models"][ym.FTW]["ready"])
                with self.assertRaisesRegex(ValueError, "YuE2-3B"):
                    ym.require_available(status, ym.DEFAULT)
                self.assertEqual(config.model_paths(root, **FTW)["model"], models / ym.FTW)
                directory = models / ym.FTW
                (directory / "model.safetensors").write_bytes(b"v1")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    ym.inspect_files(models, ym.FTW, full=True)
                (directory / "model.safetensors").write_bytes(b"v2")
                (directory / "config.json").write_bytes(b"v1-wrong")
                self.assertIn("config.json", ym.catalog(models)[ym.FTW]["error"])
                (directory / "config.json").write_bytes(b"v2")
                (directory / "weights_manifest.json").write_text('{"files":{}}')
                self.assertFalse(ym.catalog(models)[ym.FTW]["ready"])
                (directory / "weights_manifest.json").unlink()
                (models / ym.VAE / "model.safetensors").unlink()
                self.assertIn(ym.VAE, ym.catalog(models)[ym.FTW]["error"])

    def test_provenance_requires_actual_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def record(model):
                return {"files": {"model.safetensors": {"sha256": ym.pin(model)["sha256"]}}}
            w = dict(FTW, mot=record(ym.FTW), vae=record(ym.VAE))
            manifest = artifacts.generation_provenance(root, w)
            self.assertEqual(set(manifest["models"]), {ym.FTW, ym.VAE})
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                artifacts.generation_provenance(root, dict(w, mot=record(ym.DEFAULT)))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                artifacts.generation_provenance(root, dict(w, vae=record(ym.DEFAULT)))

    def test_legacy_plans_and_cross_model_rejection(self):
        legacy = SimpleNamespace(backbone={})
        modern = SimpleNamespace(backbone=core_worker.plan_identity(FTW))
        core_worker.check_plan(legacy, {})
        core_worker.check_plan(modern, FTW)
        for plan, weights in ((modern, {}), (legacy, FTW)):
            with self.assertRaisesRegex(ValueError, "ABC"):
                core_worker.check_plan(plan, weights)
        modern.backbone["vae_sha256"] = "stale"
        with self.assertRaises(ValueError):
            core_worker.check_plan(modern, FTW)

    def test_zero_scale_never_changes_either_tower(self):
        import sys
        from unittest.mock import Mock
        for name in (ym.DEFAULT, ym.FTW):
            meta = {"model_type": "yue2_ar_lora", "yue2_model": name, "supported_cot": ["off"]}
            library = Mock()
            library.get_asset.return_value = {"kind": "model", "metadata": meta}
            library.revision_file.return_value = (Path("adapter"), None)
            pipeline = Mock()
            pipeline.from_pretrained.return_value = SimpleNamespace(weights={}, model_transform=None)
            with (patch.dict(sys.modules, {"yue2": SimpleNamespace(YuE2Pipeline=pipeline)}),
                  patch.object(core_worker, "model_paths", return_value={"model": "model", "vae": "vae"}),
                  patch.object(core_worker, "generation_provenance"),
                  patch.object(core_worker, "loading_mode", return_value="staged"),
                  patch("app.yue2_app.asset_library.AssetLibrary", return_value=library),
                  patch("app.yue2_app.yue2_adapter.inspect_adapter", return_value={"metadata": meta}),
                  patch.object(ym, "provenance", return_value=None)):
                pipe = core_worker.create_pipe(Path("."), dict(yue2_model=name, cot="off",
                      style_model_asset_id="test", style_model_scale=0.0))
            self.assertIsNone(pipe.model_transform)
            self.assertNotIn("nar_companion", pipe.weights)
            self.assertNotIn("style_adapter", pipe.weights)

    def test_adapter_identity_and_legacy_companion(self):
        ym.check_adapter(ym.DEFAULT, {})
        ym.check_adapter(ym.FTW, FTW)
        for model, metadata in ((ym.FTW, {}), (ym.DEFAULT, FTW),
                                (ym.FTW, dict(FTW, nar_companion_sha256="3b")),
                                (ym.FTW, dict(FTW, base=[])),
                                (ym.FTW, dict(FTW, base={"models": {ym.FTW: {"sha256": "v1"}}}))):
            with self.assertRaises(ValueError):
                ym.check_adapter(model, metadata)

    def test_auto_stays_auto_when_worker_resolves_to_staged(self):
        import sys
        from unittest.mock import Mock
        pipeline = Mock()
        pipeline.from_pretrained.return_value.weights = {}
        with (patch.object(core_worker, "generation_provenance"),
              patch.dict(sys.modules, {"yue2": SimpleNamespace(YuE2Pipeline=pipeline)}),
              patch.object(core_worker, "model_paths", return_value={"model": "model", "vae": "vae"}),
              patch.object(core_worker, "loading_mode", return_value="staged")):
            core_worker.create_pipe(Path("."), FTW)
            kwargs = pipeline.from_pretrained.call_args.kwargs
            self.assertEqual(kwargs["model_loading"], "auto")
            self.assertEqual(kwargs["resolved_loading"], "staged")

    def test_memory_selection_accounts_for_depth_and_live_free_memory(self):
        mode = core_worker.loading_mode
        song = dict(cot="off", cfg_scale=1, memory_budget_gib=8.4)
        self.assertEqual(mode(song, ym.FTW, free_gib=7.3), "cpu-offload")
        song["semantic_sampling"] = {"max_tokens": 2275}
        self.assertEqual(mode(song, ym.FTW, free_gib=7.3), "staged")
        small = dict(cot="off", cfg_scale=1, semantic_sampling={"max_tokens": 320})
        self.assertEqual(mode(small, ym.FTW, free_gib=24), "gpu")
        self.assertEqual(mode(small, ym.FTW, free_gib=9), "staged")
        self.assertEqual(mode(small, ym.DEFAULT, free_gib=9), "gpu")
        self.assertEqual(mode(small, ym.FTW, free_gib=4), "cpu-offload")
        self.assertEqual(mode(dict(small, memory_budget_gib=6), ym.FTW, free_gib=24), "cpu-offload")
        self.assertEqual(mode(dict(small, model_loading="cpu-offload"), ym.FTW, free_gib=24), "cpu-offload")


class NodeTests(unittest.TestCase):
    def test_both_installers_and_examples(self):
        from comfyui_nodes import nodes
        root = Path(__file__).resolve().parents[1]
        for name in ("nodes.py", "client.py"):
            self.assertEqual((root / name).read_bytes(), (root / "comfyui_nodes" / name).read_bytes())
        schema = nodes.YuE2ModelLoader.INPUT_TYPES()["optional"]
        self.assertEqual(list(schema)[-1], "yue2_model")
        self.assertEqual(schema["yue2_model"][0], [ym.DEFAULT, ym.FTW])
        for file in (root / "workflows").glob("*.json"):
            for item in json.loads(file.read_text("utf8"))["nodes"]:
                if item["type"] == "YuE2ModelLoader":
                    expected = ym.FTW if file.name.startswith("07") else ym.DEFAULT
                    self.assertEqual(item["widgets_values"][3:], ["auto", "sdpa", 256, expected])
                if item["type"] == "YuE2GenerateSong":
                    self.assertEqual(item["widgets_values"][4], "fixed")
                    self.assertEqual(item["widgets_values"][-1], 0)

    def test_handle_propagation_and_wrong_service(self):
        from comfyui_nodes import nodes
        ready = {"capabilities": {"generation": True}, "models": {"model": True, "vae": True}}
        with patch.object(nodes.client, "ensure_service", return_value={"ready": ready}):
            loader = nodes.YuE2ModelLoader()
            old, _ = loader.load("torch", 20, True)
            self.assertEqual(nodes.base_request(old)["yue2_model"], ym.DEFAULT)
            with self.assertRaises(RuntimeError):
                loader.load("torch", 20, True, **FTW)
            ready["yue2_models"] = {ym.FTW: {"ready": True, "layers": 38, "path": "model"}}
            handle, status = loader.load("torch", 20, True, **FTW)
            self.assertEqual(json.loads(status)["layers"], 38)
            self.assertEqual(nodes.base_request(handle)["yue2_model"], ym.FTW)
            with self.assertRaisesRegex(ValueError, "底模"):
                nodes.YuE2GenerateSong().generate(handle, "style", "lyrics", "off", 3, 1, 1,
                                                 trained_style_model={"asset_id": "legacy"})
