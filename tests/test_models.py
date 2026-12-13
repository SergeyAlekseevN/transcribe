import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from test_transcribe import AudioCase
import models
import transcribe


class NemotronTests(unittest.TestCase):
    def test_worker_uses_a_local_snapshot_offline_without_token(self):
        audio = Path("test audio.wav")
        snapshot = Path("cached model")
        result = subprocess.CompletedProcess([], 0, stdout='[[0.1, 2.0, "SPEAKER_00"]]')
        with patch.dict(os.environ, HF_TOKEN="fixture"), \
                patch.object(models, "NEMOTRON_PYTHON", Path(sys.executable)), \
                patch.object(models, "nemotron_snapshot", return_value=snapshot), \
                patch("subprocess.run", return_value=result) as run:
            self.assertEqual(transcribe.diarize(audio, "nemotron", None, None),
                             [[0.1, 2.0, "SPEAKER_00"]])
        command = run.call_args.args[0]
        self.assertEqual(command[-2:], [snapshot, audio])
        self.assertEqual(command[-3].name, "nemotron.py")
        env = run.call_args.kwargs["env"]
        self.assertNotIn("HF_TOKEN", env)
        self.assertEqual(env["HF_HUB_OFFLINE"], "1")

    def test_missing_environment_reports_setup_before_download(self):
        with patch("os.access", return_value=False), patch.object(models, "snapshot") as download:
            with self.assertRaisesRegex(RuntimeError, "setup.sh"):
                models.nemotron_turns("test.wav")
            download.assert_not_called()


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

    def test_diarizer_selection_and_token(self):
        src = self.root / "speech.m4a"
        src.touch()
        with patch.dict(os.environ, {}, clear=True), patch.object(models, "local_snapshot", return_value=None):
            self.assertEqual(self.run_cli(src, "-o", self.root / "default"), 0)
            self.assertEqual(self.diar.call_args.args[1:], ("nemotron", None, None))
            default = json.loads((self.root / "default/speech.json").read_text())
            self.assertEqual(default["diarizer"], "nemotron")
            self.assertNotEqual(self.run_cli(src, "--diarizer", "pyannote"), 0)
            self.assertIn("HF_TOKEN", self.out.getvalue())
            self.diar.reset_mock()
            self.assertEqual(self.run_cli(src, "--no-diarization"), 0)
        self.diar.assert_not_called()
        out = self.root / "transcripts"
        data = json.loads((out / "speech.json").read_text())
        self.assertIsNone(data["diarizer"])
        self.assertIsNone(data["segments"][0]["speaker"])
        self.assertNotIn("[None]", (out / "speech.srt").read_text())
        self.assertEqual((out / "speech.txt").read_text().strip(), "Привет")

    def test_speaker_limits_route_to_pyannote(self):
        src = self.root / "call.wav"
        src.touch()
        for i, (opts, bounds) in enumerate([
            (["--min-speakers", 2], (2, None)),
            (["--max-speakers", 4], (None, 4)),
            (["--min-speakers", 2, "--max-speakers", 2], (2, 2)),
            (["--diarizer", "pyannote"], (None, None)),
        ]):
            self.assertEqual(self.run_cli(src, *opts, "-o", self.root / str(i)), 0)
            self.assertEqual(self.diar.call_args.args[1:], ("pyannote", *bounds))

    def test_incompatible_diarizer_options_fail_before_extraction(self):
        for opts in (["--min-speakers", 2], ["--max-speakers", 3], ["--no-diarization"]):
            with self.assertRaises(SystemExit) as raised:
                self.run_cli("demo.wav", "--diarizer", "nemotron", *opts)
            self.assertEqual(raised.exception.code, 2)
        self.assertFalse(self.extracted)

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
