import json
from pathlib import Path
from unittest.mock import patch
from profiles import storage, review
from test_profiles import sample
from test_transcribe import AudioCase


class ArchiveTests(AudioCase):
    def setUp(self):
        super().setUp()
        self.src = self.root/"recording.m4a"
        self.src.write_bytes(b"sound")
        self.diar.return_value = [(0, 1, "SPEAKER_01")]
        self.assertEqual(self.run_cli(self.src, "--keep-wav"), 0)
        self.path = self.root/"transcripts/recording.json"
        self.extract_count = len(self.extracted)

    def test_dry_run_and_missing_audio(self):
        self.assertEqual(self.run_cli("--identify", self.root, "--dry-run"), 0)
        self.assertIn("К обработке", self.out.getvalue())
        self.assertFalse(storage.database().exists())
        self.assertFalse(review.queue_path(self.path).exists())
        self.assertEqual(len(self.extracted), self.extract_count)
        self.src.unlink()
        self.assertEqual(self.run_cli("--identify", self.path, "--dry-run"), 0)
        self.path.with_suffix(".wav").unlink()
        self.assertEqual(self.run_cli("--identify", self.path, "--dry-run"), 1)

    def test_saved_json_and_changed_audio(self):
        self.src.write_bytes(b"different")
        self.assertEqual(self.run_cli("--identify", self.path, "--dry-run"), 1)
        self.assertIn("SHA-256", self.out.getvalue())

    def test_batch_review_and_no_asr(self):
        with storage.store(True) as db:
            storage.add(db, "Анна", [sample()])
        with patch("profiles.embeddings.samples", return_value={"SPEAKER_01":[sample()]}):
            self.assertEqual(self.run_cli("--identify", self.root), 0)
        self.assertEqual(self.asr.call_count, 1)
        self.assertTrue(review.queue_path(self.path).exists())
        with patch("builtins.input", side_effect=["да", "Ольга"]):
            self.assertEqual(self.run_cli("--review"), 0)
        named = self.path.with_suffix(".named.json")
        self.assertEqual(json.loads(named.read_text())["speaker_names"], {"SPEAKER_01":"Ольга"})
        self.assertEqual(self.run_cli("--identify", self.root), 0)
        self.assertIn("уже подписано", self.out.getvalue())

    def test_legacy_source_needs_explicit_audio(self):
        doc = json.loads(self.path.read_text())
        del doc["source"]["sha256"]
        self.path.write_text(json.dumps(doc))
        self.assertEqual(self.run_cli("--identify", self.path, "--dry-run"), 1)
        self.assertEqual(self.run_cli("--identify", self.path, "--audio", self.src, "--dry-run"), 0)
