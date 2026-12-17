import random
import tempfile
import unittest
from pathlib import Path


class TinyBlock:
    pass


def tiny_model():
    from torch import nn
    block = TinyBlock(); block.self_attn = TinyBlock(); block.mlp = TinyBlock()
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        setattr(block.self_attn, name, nn.Linear(4, 4, bias=False))
    block.mlp.gate_proj = nn.Linear(4, 6, bias=False)
    block.mlp.up_proj = nn.Linear(4, 6, bias=False)
    block.mlp.down_proj = nn.Linear(6, 4, bias=False)
    model = TinyBlock(); model.model = TinyBlock(); model.model.layers = [block]
    return model


class CheckpointTests(unittest.TestCase):
    def test_restores_parameters_optimizer_and_samplers(self):
        import numpy as np
        import torch
        from app.yue2_app.yue2_adapter import attach_ar_lora
        from app.yue2_app.yue2_trainer import inspect_training_checkpoint, load_training_checkpoint, save_training_checkpoint
        with tempfile.TemporaryDirectory() as temporary:
            model = tiny_model(); attached = attach_ar_lora(model, 2)
            params = [p for module in attached.values() for p in (module.A, module.B)]
            optimizer = torch.optim.AdamW(params, lr=1e-4)
            loss = sum(parameter.sum() for parameter in params); loss.backward(); optimizer.step()
            expected = [parameter.detach().clone() for parameter in params]
            sampler = random.Random(12); numpy_generator = np.random.default_rng(34)
            sampler.random(); numpy_generator.random()
            save_training_checkpoint(Path(temporary) / "step", attached=attached, optimizer=optimizer,
                                     step=7, rank=2, identity="fixed", sampler=sampler,
                                     numpy_generator=numpy_generator, history=[{"step": 7}],
                                     best_validation=1.25, metadata={"training_identity": "fixed", "step": 7})
            checked = inspect_training_checkpoint(Path(temporary) / "step", identity="fixed", step=7)
            self.assertEqual(checked["adapter"]["rank"], 2)
            with self.assertRaisesRegex(ValueError, "训练记录"):
                inspect_training_checkpoint(Path(temporary) / "step", identity="other", step=7)
            expected_python = sampler.random(); expected_numpy = numpy_generator.random()
            with torch.no_grad():
                for parameter in params: parameter.zero_()
            sampler.random(); numpy_generator.random()
            state = load_training_checkpoint(Path(temporary) / "step", attached=attached,
                                             optimizer=optimizer, identity="fixed", sampler=sampler,
                                             numpy_generator=numpy_generator)
            self.assertEqual(state["step"], 7)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(expected, params)))
            self.assertEqual(sampler.random(), expected_python)
            self.assertEqual(numpy_generator.random(), expected_numpy)

    def test_training_config_rejects_truncation_and_boolean_numbers(self):
        from app.yue2_app.yue2_trainer import training_config
        for key, value in [('rank', 8.7), ('steps', True), ('steps', 1.3),
                           ('gradient_accumulation', False), ('codec_window_tokens', 256.7),
                           ('validate_every', None), ('seed', float('inf')),
                           ('learning_rate', None), ('user_fraction', True)]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                training_config({key: value})
        self.assertEqual(training_config({'rank':'16', 'steps':250.0})['steps'], 250)
        self.assertEqual(training_config({'learning_rate':'5e-7'})['learning_rate'], 5e-7)

    def test_rejects_identity_change(self):
        from app.yue2_app.yue2_trainer import training_config
        config = training_config({"rank": 16})
        self.assertEqual(config["mode"], "cot_off_ar_lora")
        self.assertEqual(config["codec_window_tokens"], 768)
        with self.assertRaises(ValueError):
            training_config({"rank": 3})
        with self.assertRaises(ValueError):
            training_config({"codec_window_tokens": 128})

    def test_training_and_validation_windows_are_bounded_and_reproducible(self):
        import numpy as np
        from app.yue2_app.yue2_trainer import _training_codec_window, _validation_codec_windows
        codec = np.arange(2000)
        one = _training_codec_window(codec, 768, np.random.default_rng(17))
        two = _training_codec_window(codec, 768, np.random.default_rng(17))
        self.assertTrue(np.array_equal(one, two))
        self.assertEqual(len(one), 768)
        windows = _validation_codec_windows(codec, 768)
        self.assertEqual([int(item[0]) for item in windows], [0, 616, 1232])
        self.assertTrue(all(len(item) == 768 for item in windows))
        short = np.arange(200)
        self.assertIs(_training_codec_window(short, 768, np.random.default_rng(1)), short)
        self.assertIs(_validation_codec_windows(short, 768)[0], short)

    def test_winning_step_survives_chart_limit_and_resume(self):
        from app.yue2_app.yue2_trainer import _trim_history, _best_validation_step
        history = []
        for step in range(1, 2066):
            history.append({"step": step, "validation_loss": {60: 3.99, 200: 5.5, 2060: 3.99}.get(step)})
            _trim_history(history)
        self.assertEqual(len(history), 2000)
        self.assertEqual(_best_validation_step(history, 2065), (60, 3.99))
        self.assertEqual(history[-1]["step"], 2065)
        history = list(history)
        history.append({"step": 2066, "validation_loss": 3.75})
        _trim_history(history)
        self.assertEqual(_best_validation_step(history, 2066), (2066, 3.75))
        self.assertEqual(len(history), 2000)

    def test_best_validation_checkpoint_is_selected_deterministically(self):
        from app.yue2_app.yue2_trainer import _best_validation_step
        history = [
            {"step": 100, "validation_loss": 4.0},
            {"step": 200, "validation_loss": 3.8},
            {"step": 300, "validation_loss": 3.8},
            {"step": 400, "validation_loss": None},
        ]
        self.assertEqual(_best_validation_step(history, 800), (200, 3.8))
        self.assertEqual(_best_validation_step([], 800), (800, None))


if __name__ == "__main__":
    unittest.main()
