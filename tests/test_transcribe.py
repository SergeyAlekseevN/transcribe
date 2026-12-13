import io
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import transcribe as cli


class AudioCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.extracted = []

        def extract(src, dest):
            self.extracted.append(src)
            self.assertFalse(dest.exists())
            dest.write_bytes(b"converted")

        def stub(context):
            obj = context.start()
            self.addCleanup(context.stop)
            return obj

        stub(patch.dict(os.environ, HF_TOKEN="fake", TRANSCRIBE_DATA_DIR=str(self.root/"private"), XDG_CONFIG_HOME=str(self.root/"config")))
        stub(patch("shutil.which", return_value="ffmpeg"))
        stub(patch.object(cli, "extract_audio", side_effect=extract))
        self.asr = stub(patch.object(cli, "transcribe", return_value={
            "segments": [{"start": 0, "end": 1, "text": " Привет "}]
        }))
        self.diar = stub(patch.object(cli, "diarize", return_value=[(0, 1, "A")]))

    def run_cli(self, *args):
        self.out = io.StringIO()
        with patch("sys.argv", ["transcribe", *map(str, args)]), \
                redirect_stdout(self.out), redirect_stderr(self.out):
            return cli.main()


class SingleTests(AudioCase):
    def test_output_link_rejected_before_resolving_it(self):
        src = self.root / "note.m4a"
        src.write_bytes(b"original")
        out = self.root / "transcripts"
        target = self.root / "elsewhere"
        out.symlink_to(target)
        for options in ([], ["-o", out]):
            self.assertEqual(self.run_cli(src, *options), 1)
            self.assertFalse(target.exists())
        self.assertFalse(self.extracted)

    def test_same_directory_preserves_original(self):
        src = self.root / "звук.wav"
        src.write_bytes(b"original")
        self.assertEqual(self.run_cli(src, "-o", self.root), 0)
        self.assertEqual(src.read_bytes(), b"original")
        self.assertEqual(self.extracted, [src])
        self.assertIn("Привет", src.with_suffix(".txt").read_text())
        self.assertIn("[A]", src.with_suffix(".srt").read_text())
        data = json.loads(src.with_suffix(".json").read_text())
        self.assertEqual(data["segments"][0]["speaker"], "A")

    def test_existing_wav_never_used_or_removed(self):
        src = self.root / "clip.mp4"
        src.touch()
        old = src.with_suffix(".wav")
        old.write_bytes(b"other")
        self.assertEqual(self.run_cli(src, "-o", self.root, "--sequential"), 0)
        self.assertEqual(old.read_bytes(), b"other")
        self.assertEqual(self.extracted, [src])

    def test_conflict_leaves_results_untouched(self):
        src = self.root / "clip.m4a"
        src.touch()
        old = src.with_suffix(".txt")
        old.write_text("edited")
        self.assertNotEqual(self.run_cli(src, "-o", self.root), 0)
        self.assertEqual(old.read_text(), "edited")
        self.assertFalse(self.extracted)
        self.assertFalse(src.with_suffix(".srt").exists())

    def test_keep_wav(self):
        src = self.root / "clip.m4a"
        src.touch()
        self.assertEqual(self.run_cli(src, "--keep-wav"), 0)
        self.assertEqual((self.root / "transcripts/clip.wav").read_bytes(), b"converted")

    def test_failed_render_publishes_nothing(self):
        src = self.root / "clip.m4a"
        src.touch()
        with patch.object(cli, "write_txt", side_effect=OSError("full")):
            self.assertNotEqual(self.run_cli(src), 0)
        self.assertEqual(list((self.root / "transcripts").iterdir()), [])

    def test_failed_ffmpeg(self):
        src = self.root / "clip.m4a"
        src.touch()
        with patch.object(cli, "extract_audio", side_effect=subprocess.CalledProcessError(1, "ffmpeg")):
            self.assertNotEqual(self.run_cli(src), 0)
        self.asr.assert_not_called()

    def test_srt_rollover(self):
        self.assertEqual(cli.fmt_srt_time(59.9999), "00:01:00,000")
        self.assertEqual(cli.fmt_srt_time(3599.9999), "01:00:00,000")

    def test_competing_output_survives_partial_publish(self):
        src = self.root / "clip.m4a"
        src.touch()
        link = os.link

        def compete(staged, target):
            if target.suffix == ".srt":
                target.write_text("other process")
            link(staged, target)

        with patch("os.link", side_effect=compete):
            self.assertNotEqual(self.run_cli(src, "-o", self.root), 0)
        self.assertEqual(src.with_suffix(".srt").read_text(), "other process")
        self.assertFalse(src.with_suffix(".txt").exists())
        self.assertFalse(src.with_suffix(".json").exists())

    def test_no_overlap(self):
        result = cli.assign_speakers([dict(start=1, end=3, text="a")], [(0, 1, "B")])
        self.assertEqual(result[0]["speaker"], "UNKNOWN")
