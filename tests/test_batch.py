import hashlib
import json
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
        self.assertEqual(self.diar.call_args.args[1:], ("nemotron", None, None))
        self.assertEqual(self.scan(), 0)
        self.assertEqual(self.extracted, [a, b])
        self.assertEqual(self.scan("zoom", "--stable-age", 0), 0)
        self.assertEqual(self.extracted, [a, b, c])

    def test_zoom_explicit_pyannote_preserves_legacy_results(self):
        src = self.clip("room/a.m4a")
        self.assertEqual(self.scan("zoom", "--diarizer", "pyannote"), 0)
        self.assertEqual(self.diar.call_args.args[1:], ("pyannote", 2, 3))
        path = src.parent / "transcripts/a.json"
        data = json.loads(path.read_text())
        self.assertEqual(data.pop("diarizer"), "pyannote")
        path.write_text(json.dumps(data))
        self.assertEqual(self.scan("zoom", "--diarizer", "pyannote"), 0)
        self.assertIn("Уже готово", self.out.getvalue())
        self.assertEqual(self.scan(), 1)
        self.assertEqual(self.extracted, [src])

    def test_memos_backend_is_part_of_completion(self):
        src = self.clip("rec/audio/a.m4a")
        self.assertEqual(self.scan("memos"), 0)
        self.assertEqual(self.diar.call_args.args[1:], ("nemotron", None, None))
        self.assertEqual(self.scan("memos", "--diarizer", "nemotron"), 0)
        self.assertEqual(self.scan("memos", "--diarizer", "pyannote"), 1)
        self.assertEqual(self.extracted, [src])
        path = src.parent.parent / "transcript/a.json"
        data = json.loads(path.read_text())
        data.pop("diarizer")
        path.write_text(json.dumps(data))
        self.assertEqual(self.scan("memos"), 1)
        self.assertEqual(self.scan("memos", "--diarizer", "pyannote"), 0)
        self.assertIn("Уже готово", self.out.getvalue())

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

    def test_same_size_and_timestamp_do_not_prove_completion(self):
        src = self.clip("meeting/a.m4a")
        stat = src.stat()
        self.assertEqual(self.scan(), 0)
        result = src.parent / "transcripts/a.json"
        saved = result.read_bytes()
        self.assertEqual(json.loads(saved)["source"]["sha256"], hashlib.sha256(b"audio").hexdigest())
        src.write_bytes(b"other")
        os.utime(src, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        self.assertEqual(self.scan("zoom", "--dry-run"), 1)
        self.assertEqual(self.scan(), 1)
        self.assertEqual(result.read_bytes(), saved)
        self.assertEqual(self.extracted, [src])

    def test_unverified_old_results_are_conflicts(self):
        src = self.clip("meeting/a.m4a")
        self.assertEqual(self.scan("zoom", "--whisper"), 0)
        result = src.parent / "transcripts/a.json"
        data = json.loads(result.read_text())
        data["source"].pop("sha256", None)
        result.write_text(json.dumps(data))
        self.assertEqual(self.scan("zoom", "--whisper"), 1)
        for key in ("source", "speakers", "diarization"):
            data.pop(key)
        result.write_text(json.dumps(data))
        self.assertEqual(self.scan("zoom", "--whisper", "--min-speakers", 6), 1)
        self.assertEqual(json.loads(result.read_text()), data)
        self.assertEqual(self.extracted, [src])

    def test_unsafe_log_never_touches_audio(self):
        for mode, name, log_name in [
            ("zoom", "zoom/a.m4a", "zoom/transcripts/transcribe.log"),
            ("memos", "memo/audio/b.m4a", "memo/logs/transcribe.log"),
        ]:
            src = self.clip(name)
            log = self.root / log_name
            log.parent.mkdir(parents=True)
            for link in (os.link, os.symlink):
                with self.subTest(mode=mode, link=link.__name__):
                    link(src, log)
                    try:
                        self.assertEqual(self.scan(mode, "--dry-run"), 1)
                        self.assertEqual(self.scan(mode), 1)
                        self.assertEqual(src.read_bytes(), b"audio")
                        self.assertFalse(self.extracted)
                    finally:
                        log.unlink()

    def test_log_swapped_after_preview_is_checked_on_open(self):
        src = self.clip("meeting/a.m4a")
        log = src.parent / "transcripts/transcribe.log"
        original = os.open

        def swap(path, flags, *args, **kwargs):
            if Path(path).name == log.name and not log.exists():
                os.link(src, log)
            return original(path, flags, *args, **kwargs)

        with patch("os.open", side_effect=swap):
            self.assertEqual(self.scan(), 1)
        self.assertEqual(src.read_bytes(), b"audio")
        self.assertFalse(self.extracted)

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
