"""Exercise native instrumental plans without requiring models or CUDA."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.yue2_app import instrumental
from app.yue2_app.assistant_rules.yue2_abc import parse_abc

ROOT = Path(__file__).resolve().parents[1]
SCORE = """X:1
T:
M:4/4
L:1/32
Q:1/4=76
V: Vocal clef=treble name="Vocal Melody" snm="Vocal"
V: Ins clef=treble name="Ins Melody" snm="Inst."
K:C
% intro
V: Vocal
"C"z32|"Am"z32|
V: Ins
E4G4c8G16|A,32|
% verse
V: Vocal
"C"=C8E8"G/B"G16-|"G"G16z16|"F"z32|"G"z32|
V: Ins
Z2|A8G8F16|G32|
% chorus
V: Vocal
M:3/4
K:G
"G"^C4D4E8G8|
V: Ins
M:3/4
K:G
F24|
"""


class InstrumentalPlanTest(unittest.TestCase):
    def test_preserves_notes_chord_offsets_changes_and_instrumental_fills(self):
        before = parse_abc(SCORE)
        text = instrumental.instrumental_abc(SCORE)
        after = parse_abc(text)
        self.assertFalse(after.voices["Vocal"].notes)
        self.assertEqual(after.voices["Vocal"].chords, before.voices["Vocal"].chords)
        self.assertEqual(after.voices["Vocal"].bars, before.voices["Vocal"].bars)
        self.assertEqual(after.voices["Vocal"].keys, before.voices["Vocal"].keys)
        for note in before.voices["Vocal"].notes:
            self.assertIn(note, after.voices["Ins"].notes)
        self.assertIn('"C"z16"G/B"z16|"G"z32|', text)
        self.assertIn("E4G4c8G16|A,32|", text)
        self.assertIn("=C8E8G16-|G16z16|A8G8F16|G32|", text)
        self.assertEqual(instrumental.instrumental_abc(text), text)

    def test_only_new_instrumental_plans_are_eligible(self):
        for flag, external, truncated, text in ((False, None, False, SCORE), ("false", None, False, SCORE),
                                               (True, SCORE, False, SCORE), (True, None, True, SCORE),
                                               (True, None, False, None)):
            with self.subTest(flag=flag, external=bool(external), truncated=truncated):
                plan = SimpleNamespace(abc=text, truncated=truncated, request=SimpleNamespace(abc=external), timing={})
                instrumental.prepare_plan(None, plan, {"instrumental": flag, "abc": external})
                self.assertEqual(plan.abc, text)
                self.assertEqual(plan.timing, {})

    def test_unrecognized_or_broken_tie_keeps_original_tokens(self):
        # A tie from a retained bar would enter a bar taken from the lead.
        tied = SCORE.replace('E4G4c8G16|A,32|', 'E4G4c8G16|A,32-|').replace('Z2|', 'A,32|Z|')
        parse_abc(tied)
        for text in ("X:1\nK:C\nCDEF|", tied):
            plan = SimpleNamespace(abc=text, truncated=False, request=SimpleNamespace(abc=None),
                                   timing={}, abc_ids=[12], prefix=[15])
            instrumental.prepare_plan(None, plan, {"instrumental": True})
            self.assertEqual((plan.abc, plan.abc_ids, plan.prefix), (text, [12], [15]))
            self.assertEqual(plan.timing["instrumental_routing"], "unsupported_score")

    def test_rebuilds_token_prefix_and_round_trips_exact_plan(self):
        with patch.object(sys, "path", [str(ROOT / "vendor"), *sys.path]), tempfile.TemporaryDirectory() as tmp:
            from yue2.pipeline import SymbolicPlan
            from yue2.protocol import SongRequest, token_prefixes
            tokenizer = SimpleNamespace(encode=lambda s: list(s.encode("utf-8")))
            req = SongRequest(style="piano", lyrics="[instrumental]", seed=42, cot="full")
            ids = tokenizer.encode(SCORE)
            plan = SymbolicPlan(req, SCORE, ids, token_prefixes(req, tokenizer, ids), {"seconds": 3.5})
            instrumental.prepare_plan(SimpleNamespace(tokenizer=tokenizer), plan, {"instrumental": "on"})
            self.assertNotEqual(plan.abc_ids, ids)
            self.assertEqual(plan.abc_ids, tokenizer.encode(plan.abc))
            self.assertEqual(plan.prefix, token_prefixes(req, tokenizer, plan.abc_ids))
            self.assertEqual(plan.timing["seconds"], 3.5)
            plan.save(Path(tmp))
            self.assertEqual(SymbolicPlan.load(Path(tmp)), plan)
