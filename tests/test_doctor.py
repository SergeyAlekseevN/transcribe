import hashlib
import io
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import patch

import models
import transcribe


class DoctorTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for context in [patch.object(models, "HUB", self.root),
                        patch.object(models, "NEMOTRON_SHA256", hashlib.sha256(b"test").hexdigest()),
                        patch.object(models, "snapshot", side_effect=AssertionError("download")),
                        patch.dict(os.environ, HF_TOKEN="private-fixture", TRANSCRIBE_DATA_DIR=str(self.root/"data"))]:
            context.start()
            self.addCleanup(context.stop)
        probe = patch("subprocess.run")
        self.run_probe = probe.start()
        self.addCleanup(probe.stop)

    def populate(self, repo):
        snapshot = self.root / ("models--" + repo.replace("/", "--")) / "snapshots" / models.REVISIONS[repo]
        for name in models.FILES[repo]:
            path = snapshot / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"test")
        return snapshot

    def doctor(self, *args):
        self.output = io.StringIO()
        with patch("sys.argv", ["transcribe", "--doctor", *args]), \
                redirect_stdout(self.output), redirect_stderr(self.output):
            return transcribe.main()

    def test_default_offline_without_pyannote_or_secret(self):
        self.populate(models.GIGAAM)
        self.populate(models.NEMOTRON)
        self.assertEqual(self.doctor(), 0)
        self.assertNotIn("private-fixture", self.output.getvalue())
        self.assertEqual(self.run_probe.call_count, 3)
        for call in self.run_probe.call_args_list:
            env = call.kwargs["env"]
            self.assertEqual(env["HF_HUB_OFFLINE"], "1")
            self.assertNotIn("HF_TOKEN", env)
        self.assertEqual(self.run_probe.call_args.args[0][0], models.NEMOTRON_PYTHON)

    def test_cold_cache_is_untouched_and_all_errors_are_shown(self):
        self.run_probe.side_effect = FileNotFoundError()
        self.assertEqual(self.doctor(), 1)
        for label in ["FFmpeg", "./setup.sh", models.GIGAAM, models.NEMOTRON]:
            self.assertIn(label, self.output.getvalue())
        self.assertEqual(list(self.root.iterdir()), [])

    def test_damaged_nemotron_weights(self):
        self.populate(models.GIGAAM)
        snapshot = self.populate(models.NEMOTRON)
        (snapshot / "model.safetensors").write_bytes(b"corrupted")
        self.assertEqual(self.doctor(), 1)
        self.assertIn("Контрольная сумма", self.output.getvalue())

    def test_only_selected_models_required(self):
        self.populate(models.GIGAAM)
        self.assertEqual(self.doctor("--no-diarization"), 0)
        self.assertEqual(self.doctor("--diarizer", "pyannote"), 1)
        snapshot = self.populate(models.PYANNOTE)
        self.assertEqual(self.doctor("--diarizer", "pyannote"), 0)
        self.assertIn("pyannote.audio", self.run_probe.call_args.args[0][-1])
        (snapshot / "config.yaml").write_bytes(b"")
        self.assertEqual(self.doctor("--diarizer", "pyannote"), 1)

    def test_timeout_or_failed_import_blocks_readiness(self):
        self.populate(models.GIGAAM)
        for failure in [subprocess.TimeoutExpired("python", 60), subprocess.CalledProcessError(1, "python")]:
            self.run_probe.side_effect = [None, failure]
            self.assertEqual(self.doctor("--no-diarization"), 1)

    def test_no_silent_fallback_for_audio_options(self):
        with self.assertRaises(SystemExit) as exc:
            self.doctor("--whisper")
        self.assertEqual(exc.exception.code, 2)
        self.run_probe.assert_not_called()
