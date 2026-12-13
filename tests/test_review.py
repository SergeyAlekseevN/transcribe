import json
from unittest.mock import patch

from profiles import matching, review, storage
from test_profiles import ProfileCase, sample
from test_transcribe import AudioCase
from transcribe import publish


class Ranking(ProfileCase):
    def test_abstain_for_unknown_close_second_or_same_person_twice(self):
        gallery = {"1": ("Катя", [sample()[0]])}
        voices = {"SPEAKER_01": [sample()]}
        self.assertEqual(matching.rank(voices, gallery), {"SPEAKER_01": ("1", "Катя")})
        self.assertEqual(matching.rank({"a": [sample(1)]}, gallery), {})
        self.assertEqual(matching.rank(dict(voices, other=[sample()]), gallery), {})
        gallery["2"] = ("Оля", [sample()[0]])
        self.assertEqual(matching.rank(voices, gallery), {})

    def test_queue_no_raw_transcript_or_vectors(self):
        path = self.root/"x.json"
        data = {"segments": [{"start": 1, "end": 5, "text": "sample-secret", "speaker": "SPEAKER_00"}]}
        path.write_text(json.dumps(data))
        with storage.store(True) as db:
            pid = storage.add(db, "Маша", [sample()])
        review.enqueue(path, review.named_item(path).fingerprint(), {"SPEAKER_00": (pid, "Маша")})
        queued = review.queue_path(path)
        self.assertNotIn("sample-secret", queued.read_text())
        self.assertEqual(queued.stat().st_mode & 0o777, 0o600)
        with patch("builtins.input", side_effect=["да","да"]):
            self.assertEqual(review.pending(publish), 0)
        self.assertFalse(queued.exists())
        result = json.loads(path.with_suffix(".named.json").read_text())
        self.assertEqual(result["speaker_assignments"]["SPEAKER_00"]["method"], "confirmed")
        self.assertEqual(json.loads(path.read_text()), data)


class Integration(AudioCase):
    def test_profiles_skipped_or_queued(self):
        src = self.root/"file.m4a"
        src.touch()
        with storage.store(True) as db:
            storage.add(db, "Иван", [sample()])
        self.diar.return_value = [(0, 1, "SPEAKER_01")]
        with patch("profiles.embeddings.samples", return_value={"SPEAKER_01": [sample()]}) as extract, \
                patch("sys.stdin.isatty", return_value=False):
            self.assertEqual(self.run_cli(src, "--no-profiles", "-o", self.root), 0)
            extract.assert_not_called()
            self.assertEqual(self.run_cli(src), 0)
            self.assertTrue(review.queue_path(self.root/"transcripts/file.json").exists())

    def test_no_lost_transcript_when_matching_fails(self):
        src = self.root/"file.m4a"
        src.touch()
        with storage.store(True) as db:
            storage.add(db, "Иван", [sample()])
        self.diar.return_value = [(0, 1, "SPEAKER_01")]
        with patch("profiles.embeddings.samples", side_effect=RuntimeError("bad model")):
            self.assertEqual(self.run_cli(src), 0)
            self.assertTrue((self.root/"transcripts/file.json").exists())
            self.assertIn("Имена пропущены", self.out.getvalue())
