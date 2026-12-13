import unittest
from unittest.mock import patch
import json
from profiles import storage
from test_profiles import sample
from dataclasses import replace

from profiles import quality
from profiles.storage import MODEL
from test_transcribe import AudioCase


class QualityTests(unittest.TestCase):
    def test_gate_requires_representative_holdout(self):
        good = quality.Evidence(MODEL, 300, 20, 299, 0, True, True)
        self.assertTrue(good.eligible())
        self.assertAlmostEqual(good.coverage, 299/320)
        for change in (dict(independent=False), dict(representative=False), dict(assigned=298),
                       dict(wrong=1), dict(model="other"), dict(unknown=0), dict(wrong=-1)):
            self.assertFalse(replace(good, **change).eligible())
        self.assertFalse(quality.EVALUATION.eligible())
        self.assertTrue(replace(good, known=1000, assigned=1000, wrong=2).eligible())


class AutoCLI(AudioCase):
    def test_no_unverified_automatic_names(self):
        src = self.root/"meeting.wav"
        src.touch()
        self.assertEqual(self.run_cli(src, "--auto-name"), 0)
        self.assertIn("99%", self.out.getvalue())
        self.assertFalse((self.root/"transcripts/meeting.named.json").exists())

    def test_contradictory_flags(self):
        for flag in ("--no-profiles", "--no-diarization"):
            with self.assertRaises(SystemExit):
                self.run_cli("input.wav", "--auto-name", flag)
        self.assertFalse(self.extracted)

    def test_production_gate_and_qualified_decisions(self):
        src = self.root/"test.m4a"
        src.touch()
        self.diar.return_value = [(0, 1, "SPEAKER_01")]
        with storage.store(True) as db:
            storage.add(db, "Анна", [sample()])
        with patch("profiles.embeddings.samples", return_value={"SPEAKER_01": [sample()]}), \
                patch("sys.stdin.isatty", return_value=False):
            self.assertEqual(self.run_cli(src, "--auto-name"), 0)
            self.assertFalse((self.root/"transcripts/test.named.json").exists())
            with patch.object(quality, "EVALUATION", quality.Evidence(MODEL, 310, 20, 300, 0, True, True)):
                self.assertEqual(self.run_cli(src, "--auto-name", "-o", self.root), 0)
                named = json.loads((self.root/"test.named.json").read_text())
                self.assertEqual(named["speaker_assignments"]["SPEAKER_01"]["method"], "automatic")

    def test_persistent_opt_out(self):
        config = self.root/"config/transcribe"
        config.mkdir(parents=True)
        (config/"config.toml").write_text("[profiles]\nenabled = false\n")
        src = self.root/"voice.m4a"
        src.touch()
        with storage.store(True) as db:
            storage.add(db, "Анна", [sample()])
        with patch("profiles.review.suggest") as lookup:
            self.assertEqual(self.run_cli(src), 0)
            lookup.assert_not_called()
