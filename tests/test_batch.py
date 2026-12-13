import os
import unittest
from pathlib import Path
from unittest.mock import patch

from test_transcribe import AudioCase


class BatchTests(AudioCase):
    def clip(self, name, fresh=False):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"audio")
        if not fresh:
            os.utime(path, (100, 100))
        return path

    def scan(self, mode="zoom", *options):
        return self.run_cli(self.root, "--batch", mode, *options)

    def test_all_clips_once_skip_fresh_and_unrelated_files(self):
        a = self.clip("Встреча 1/a.m4a")
        b = self.clip("Встреча 1/b.M4A")
        c = self.clip("Встреча 1/c.m4a", fresh=True)
        self.clip("Встреча 1/transcripts/other.wav")
        self.assertEqual(self.scan(), 0)
        self.assertEqual(self.extracted, [a, b])
        self.assertEqual(self.diar.call_args.args[-2:], (2, 3))
        self.assertEqual(self.scan(), 0)
        self.assertEqual(self.extracted, [a, b])
        self.assertEqual(self.scan("zoom", "--stable-age", 0), 0)
        self.assertEqual(self.extracted, [a, b, c])

    def test_preview_has_no_side_effects(self):
        self.clip("date/Запись 1/audio/test.m4a")
        before = sorted(self.root.rglob("*"))
        with patch.dict(os.environ, {}, clear=True), patch("shutil.which", return_value=None):
            self.assertEqual(self.scan("memos", "--dry-run"), 0)
        self.assertIn("test.m4a", self.out.getvalue())
        self.assertFalse(self.extracted)
        self.assertEqual(sorted(self.root.rglob("*")), before)

    def test_failed_file_retried_while_other_files_finish(self):
        a = self.clip("01/audio/a.m4a")
        b = self.clip("02/audio/b.m4a")
        self.asr.side_effect = [RuntimeError("failed"), {"segments": []}, {"segments": []}]
        self.assertNotEqual(self.scan("memos"), 0)
        self.assertTrue((b.parent.parent / "transcript/b.json").exists())
        self.assertFalse((a.parent.parent / "transcript/a.json").exists())
        self.assertTrue((a.parent.parent / "logs/transcribe.log").is_file())
        self.assertEqual(self.scan("memos"), 0)
        self.assertEqual(self.extracted, [a, b, a])

    def test_partial_output_is_not_success(self):
        self.clip("meeting/a.m4a")
        old = self.clip("meeting/transcripts/a.txt")
        self.assertNotEqual(self.scan(), 0)
        self.assertEqual(old.read_bytes(), b"audio")
        self.assertFalse(self.extracted)

    def test_changed_source_during_run(self):
        src = self.clip("meeting/a.m4a")
        def change(*args):
            src.write_bytes(b"more audio")
            return {"segments": []}
        self.asr.side_effect = change
        self.assertNotEqual(self.scan(), 0)
        self.assertFalse((src.parent / "transcripts/a.json").exists())

    def test_stale_results_protected(self):
        src = self.clip("meeting/a.m4a")
        self.assertEqual(self.scan(), 0)
        src.write_bytes(b"more audio")
        self.assertNotEqual(self.scan("zoom", "--stable-age", 0), 0)
        self.assertEqual(self.extracted, [src])

    def test_no_symlink_traversal(self):
        target = self.root / "unrelated"
        target.mkdir()
        self.clip("meeting/a.m4a")
        (self.root / "meeting/transcripts").symlink_to(target)
        self.assertNotEqual(self.scan(), 0)
        self.assertFalse(list(target.iterdir()))

    def test_missing_folder(self):
        self.assertNotEqual(self.run_cli(self.root / "missing", "--batch", "zoom", "--dry-run"), 0)

    def test_unreadable_meeting_does_not_stop_zoom(self):
        self.clip("a/bad.m4a")
        good = self.clip("b/good.m4a")
        original = Path.iterdir

        def iterdir(path):
            if path == self.root / "a":
                raise PermissionError("denied")
            return original(path)

        with patch.object(Path, "iterdir", iterdir):
            self.assertEqual(self.scan(), 1)
        self.assertEqual(self.extracted, [good])
        self.assertIn(str(self.root / "a"), self.out.getvalue())
        self.assertIn("ошибок: 1", self.out.getvalue())

    def test_memos_preview_continues_after_folder_errors(self):
        self.clip("a/01/audio/first.m4a")
        self.clip("b/01/audio/second.m4a")
        good = self.clip("b/02/audio/third.m4a")
        blocked = {self.root / "a", self.root / "b/01/audio"}
        original = Path.iterdir

        def iterdir(path):
            if path in blocked:
                raise PermissionError("denied")
            return original(path)

        before = sorted(self.root.rglob("*"))
        with patch.object(Path, "iterdir", iterdir):
            self.assertEqual(self.scan("memos", "--dry-run"), 1)
        self.assertIn(str(good), self.out.getvalue())
        self.assertIn("ошибок: 2", self.out.getvalue())
        self.assertFalse(self.extracted)
        self.assertEqual(sorted(self.root.rglob("*")), before)
