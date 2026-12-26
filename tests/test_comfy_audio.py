"""ComfyUI loads prestartup scripts before its built-in GLSL nodes."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from comfyui_nodes import nodes

ROOT = Path(__file__).resolve().parents[1]


class PrestartupTests(unittest.TestCase):
    def test_hook_preloads_backend_in_both_node_layouts(self):
        hook = ROOT / "prestartup_script.py"
        self.assertEqual(hook.read_bytes(), (ROOT / "comfyui_nodes" / hook.name).read_bytes())
        # A fresh interpreter prevents a previous soundfile import from hiding a missing hook.
        subprocess.run([sys.executable, "-c",
                        "import runpy,sys; runpy.run_path(sys.argv[1]); "
                        "assert '_cffi_backend' in sys.modules; "
                        "assert 'soundfile' not in sys.modules and 'torch' not in sys.modules",
                        str(hook)], check=True)


@unittest.skipUnless(importlib.util.find_spec("torch"), "ComfyUI audio requires torch")
class ComfyAudioTests(unittest.TestCase):
    def setUp(self):
        import torch
        self.torch = torch
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        mock_root = patch.object(nodes.client, "find_root", return_value=self.root)
        mock_root.start()
        self.addCleanup(mock_root.stop)
        ready = {"transcription": True, "voice_conversion": True, "rvc_inference": True,
                 "vocal_separation": True}
        service = patch.object(nodes.client, "ensure_service", return_value={"ready": {"capabilities": ready}})
        service.start()
        self.addCleanup(service.stop)

    def audio(self, channels=2, rate=44100):
        samples = self.torch.linspace(-0.8, 0.8, channels * 2048).reshape(1, channels, 2048)
        return {"waveform": samples, "sample_rate": rate}

    def check_audio(self, actual, expected):
        self.assertEqual(actual["sample_rate"], expected["sample_rate"])
        self.assertTrue(self.torch.equal(actual["waveform"], expected["waveform"]))

    def test_both_cover_nodes_and_transcription_use_real_wav_files(self):
        song, voice = self.audio(), self.audio(1, 24000)

        def echo(kind, payload):
            path = payload["source_path"]
            self.check_audio(nodes.audio_value(path), song)
            if kind == "transcribe":
                return {"id": "test", "result": {"abc": "X:1"}}
            self.assertEqual(kind, "voice_convert")
            if payload.get("backend") != "rvc":
                self.check_audio(nodes.audio_value(payload["reference_path"]), voice)
            return {"id": "test", "result": {"audio": path}}

        with patch.object(nodes.client, "run", side_effect=echo):
            ref = nodes.YuE2ReferenceVoiceCover().convert({}, song, voice, 30, 0.7, False, 0, 0, 0)
            self.check_audio(ref[0], song)
            rvc = nodes.YuE2RVCCover().convert({"voice_id": "test", "speaker_id": 0}, song, 0, 0.5, 0.33, 0, 0)
            self.check_audio(rvc[0], song)
            self.assertEqual(nodes.YuE2Transcribe().transcribe({}, song, True, "none")[1], "X:1")

    def test_reject_bad_input_before_file_creation_or_submission(self):
        t = self.torch
        bad = [t.empty(1, 1, 0), t.empty(2, 1, 10), t.tensor([[[float("nan")]]]),
               t.tensor([[[float("inf")]]]), t.zeros(1, 2, 1, 4)]
        inputs = [{"waveform": x, "sample_rate": 44100} for x in bad] + [self.audio(rate=0)]
        with patch.object(nodes.client, "run") as submit:
            for audio in inputs:
                with self.subTest(shape=audio["waveform"].shape, rate=audio["sample_rate"]):
                    with self.assertRaises(ValueError):
                        nodes.YuE2Transcribe().transcribe({}, audio, True, "none")
            submit.assert_not_called()
        self.assertEqual(list(self.root.glob("uploads/*")), [])

    def test_empty_or_nonfinite_service_output(self):
        import soundfile as sf
        import numpy as np
        path = self.root / "output.wav"
        for samples in ([], [float("nan")], [float("inf")]):
            sf.write(path, np.array(samples, dtype=np.float32), 48000, subtype="FLOAT")
            with self.assertRaises(ValueError):
                nodes.audio_value(str(path))
