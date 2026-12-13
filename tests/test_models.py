import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from test_transcribe import AudioCase
import models
import transcribe


class ModelTests(AudioCase):
    def test_defaults_and_explicit_whisper(self):
        src = self.root / "sample.wav"
        src.touch()
        for i, (opts, name) in enumerate([
            ([], models.GIGAAM), (["--whisper"], models.WHISPER),
            (["--precise"], models.PRECISE), (["-m", "local"], "local")
        ]):
            self.assertEqual(self.run_cli(src, "-o", self.root / str(i), *opts), 0)
            self.assertEqual(self.asr.call_args.args[1], name)

    def test_no_token_needed_without_speakers(self):
        src = self.root / "speech.m4a"
        src.touch()
        with patch.dict(os.environ, {}, clear=True), patch.object(models, "local_snapshot", return_value=None):
            self.assertNotEqual(self.run_cli(src), 0)
            self.assertEqual(self.run_cli(src, "--no-diarization"), 0)
        self.diar.assert_not_called()
        out = self.root / "transcripts"
        data = json.loads((out / "speech.json").read_text())
        self.assertIsNone(data["segments"][0]["speaker"])
        self.assertNotIn("[None]", (out / "speech.srt").read_text())
        self.assertEqual((out / "speech.txt").read_text().strip(), "Привет")

    def test_split_one_phrase_at_speaker_change(self):
        words = [SimpleNamespace(text=t, start=i, end=i + 1) for i, t in enumerate(["Как", "ты?", "Хорошо!"])]
        phrase = SimpleNamespace(text="Как ты? Хорошо!", start=0, end=3, words=words)
        fake = Mock()
        fake.transcribe_longform.return_value = {"e2e": SimpleNamespace(segments=[phrase])}
        with patch.object(models, "gigaam_model", return_value=fake):
            data = models.gigaam_segments("sample.wav", "ru")
        result = transcribe.assign_speakers(data["segments"], [(0, 2, "A"), (2, 3, "B")])
        self.assertEqual([s["text"] for s in result], ["Как ты?", "Хорошо!"])
        self.assertEqual([s["speaker"] for s in result], ["A", "B"])

    def test_cache_requires_all_assets(self):
        with patch.object(models, "HUB", self.root):
            repo = models.GIGAAM
            path = self.root / ("models--" + repo.replace("/", "--")) / "snapshots" / models.REVISIONS[repo]
            path.mkdir(parents=True)
            self.assertIsNone(models.local_snapshot(repo))
            for file in models.FILES[repo]:
                (path / file).write_text("fixture")
            self.assertEqual(models.snapshot(repo), path)
