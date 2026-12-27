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
TW = {"yue2_model": ym.TW}


class BackboneTests(unittest.TestCase):
    def test_request_and_training_defaults(self):
        self.assertEqual(ym.selected({}), ym.DEFAULT)
        self.assertNotIn("yue2_model", training_config({}))
        self.assertEqual(training_config(FTW)["yue2_model"], ym.FTW)
        for invalid in (None, 1, [], "", "YuE2-RS-FTW-4.6B", "../YuE2-3B"):
            with self.assertRaises(ValueError):
                ym.selected({"yue2_model": invalid})

    def test_doctor_recognizes_tw_alone_and_checks_all_installed_backbones(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(ym, "inspect_files", return_value={}) as check, \
                patch("app.yue2_app.model_verify.verify_bundle") as bundle:
            root = Path(tmp)
            models = root / "models"
            def install(name):
                (models / name).mkdir(parents=True, exist_ok=True)
                (models / name / "model.safetensors").touch()
            install(ym.TW)
            (models / ym.DEFAULT).mkdir()  # an empty placeholder is not a stock installation
            name, verified = core_worker.verify_doctor_models(root, {})
            self.assertEqual(name, ym.TW)
            self.assertEqual(set(verified), {ym.TW, ym.VAE})
            bundle.assert_not_called()
            install(ym.FTW)
            name, verified = core_worker.verify_doctor_models(root, {})
            self.assertEqual(name, ym.FTW)
            self.assertEqual(set(verified), {ym.TW, ym.FTW, ym.VAE})
            install(ym.DEFAULT)
            bundle.return_value = {ym.DEFAULT: {}, ym.VAE: {}}
            name, verified = core_worker.verify_doctor_models(root, {})
            self.assertEqual(name, ym.DEFAULT)
            self.assertEqual(set(verified), {*ym.DEPTH, ym.VAE})
            bundle.assert_called_once_with(root, progress=False)
            name, verified = core_worker.verify_doctor_models(root, TW)
            self.assertEqual(name, ym.TW)
            self.assertEqual(set(verified), {ym.TW, ym.VAE})
            self.assertTrue(all(c.kwargs["full"] for c in check.call_args_list))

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
            for file in (config.runtime_python(root), "vendor/yue2/__init__.py", "vendor/yue2/pipeline.py"):
                dest = root / file
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(b"mock")
                dest.chmod(0o755)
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

    def test_same_depth_merge_is_a_separate_backbone(self):
        """RS-TW and the stock 3B both have 28 layers and the same config, so only the identity tells them apart."""
        self.assertEqual(ym.DEPTH[ym.TW], ym.DEPTH[ym.DEFAULT])
        self.assertEqual(ym.CONFIG[ym.TW], ym.CONFIG[ym.DEFAULT])
        self.assertNotEqual(ym.pin(ym.TW)["sha256"], ym.pin(ym.DEFAULT)["sha256"])
        # Plans: from the other backbone, from before backbone selection, or renamed by hand.
        def plan(weights, **change):
            return SimpleNamespace(backbone={**core_worker.plan_identity(weights), **change})
        core_worker.check_plan(plan(TW), TW)
        core_worker.check_plan(plan({}), {})
        for value, weights in ((plan({}), TW), (plan(TW), {}), (SimpleNamespace(backbone={}), TW),
                               (plan({}, **TW), TW), (plan(TW, yue2_model=ym.DEFAULT), {})):
            with self.subTest(plan=value.backbone, weights=weights), self.assertRaisesRegex(ValueError, "ABC"):
                core_worker.check_plan(value, weights)
        # Style LoRAs: the same cases, and the stock 3B acoustic companion.
        def base(name, source=None):
            return {"models": {name: {"sha256": ym.pin(source or name)["sha256"]}}}
        ym.check_adapter(ym.TW, dict(TW, base=base(ym.TW)))
        ym.check_adapter(ym.DEFAULT, {"base": base(ym.DEFAULT)})
        for name, metadata in ((ym.TW, {}), (ym.TW, {"base": base(ym.DEFAULT)}), (ym.DEFAULT, dict(TW, base=base(ym.TW))),
                               (ym.TW, dict(TW, base=base(ym.TW, ym.DEFAULT))), (ym.TW, dict(TW, base=base(ym.DEFAULT))),
                               (ym.DEFAULT, {"base": base(ym.DEFAULT, ym.TW)}), (ym.TW, dict(TW, nar_companion_sha256="3b"))):
            with self.subTest(name=name, metadata=metadata), self.assertRaises(ValueError):
                ym.check_adapter(name, metadata)
        # Weights copied into the other folder never pass as that backbone.
        def record(model):
            return {"files": {"model.safetensors": {"sha256": ym.pin(model)["sha256"]}}}
        with tempfile.TemporaryDirectory() as tmp:
            manifest = artifacts.generation_provenance(Path(tmp), dict(TW, mot=record(ym.TW), vae=record(ym.VAE)))
            self.assertEqual(manifest["bundle"], ym.TW_PIN["source"])
            self.assertEqual(set(manifest["models"]), {ym.TW, ym.VAE})
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                artifacts.generation_provenance(Path(tmp), dict(TW, mot=record(ym.DEFAULT), vae=record(ym.VAE)))
        with self.assertRaisesRegex(ValueError, "首期只用于生成"):
            training_config(TW)

    def test_zero_scale_never_changes_either_tower(self):
        import sys
        from unittest.mock import Mock
        for name in ym.DEPTH:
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
        self.assertEqual(list(schema)[-2:], ["yue2_model", "vae_decoder"])
        self.assertEqual(schema["yue2_model"][0], [ym.DEFAULT, ym.FTW, ym.TW])
        for file in (root / "workflows").glob("*.json"):
            for item in json.loads(file.read_text("utf8"))["nodes"]:
                if item["type"] == "YuE2ModelLoader":
                    expected = ym.FTW if file.name.startswith("07") else ym.DEFAULT
                    self.assertEqual(item["widgets_values"][3:], ["auto", "sdpa", 256, expected])
                if item["type"] == "YuE2GenerateSong":
                    self.assertEqual(item["widgets_values"][4], "fixed")
                    self.assertEqual(item["widgets_values"][-1], 0)

    def test_saved_widget_order_restores_the_same_backbone(self):
        """ComfyUI restores widgets_values by position; widgets newer than the graph keep their defaults."""
        from comfyui_nodes import nodes
        types = nodes.YuE2ModelLoader.INPUT_TYPES()
        widgets = {**types["required"], **types["optional"]}
        self.assertEqual(list(widgets), ["backend", "memory_budget_gib", "offload_ar", "model_loading", "nar_attention",
                                         "nar_query_chunk_size", "yue2_model", "vae_decoder"])
        root = Path(__file__).resolve().parents[1]
        graphs = {file.name: item["widgets_values"] for file in (root / "workflows").glob("*.json")
                  for item in json.loads(file.read_text("utf8"))["nodes"] if item["type"] == "YuE2ModelLoader"}
        stock, ftw = (next(values for name, values in graphs.items() if name.startswith(number)) for number in ("01", "07"))
        cases = [(values, ym.FTW if name.startswith("07") else ym.DEFAULT, "standard") for name, values in graphs.items()]
        cases += [(stock[:length], ym.DEFAULT, "standard") for length in (3, 6)]  # 3B graphs saved before yue2_model
        cases += [(values[:6] + [model, decoder], model, decoder)
                  for values in (ftw, stock) for model in ym.DEPTH for decoder in nodes.VAE_DECODERS]
        ready = {"capabilities": {"generation": True}, "models": {"model": True, "vae": True},
                 "vae_decoders": {name: True for name in nodes.VAE_DECODERS[1:]},
                 "yue2_models": {name: {"ready": True, "layers": layers} for name, layers in ym.DEPTH.items()}}
        for values, backbone, decoder in cases:
            with self.subTest(values=values), patch.object(nodes.client, "ensure_service", return_value={"ready": ready}):
                inputs = {name: spec[1]["default"] if len(spec) > 1 else spec[0][0] for name, spec in widgets.items()}
                inputs.update(zip(widgets, values))
                handle, status = nodes.YuE2ModelLoader().load(**inputs)
                request = nodes.base_request(handle)
                self.assertEqual((request["yue2_model"], request.get("vae_decoder", "standard")), (backbone, decoder))
                self.assertEqual(json.loads(status)["layers"], ym.DEPTH[backbone])
                self.assertEqual(json.loads(status)["vae_decoder"], decoder)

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
