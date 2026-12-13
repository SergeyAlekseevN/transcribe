import json
from unittest.mock import patch

from test_transcribe import AudioCase


class SpeakerNamesTests(AudioCase):
    def setUp(self):
        super().setUp()
        self.src = self.root / "Разговор 1.v2.json"
        self.doc = {
            "segments": [
                {"start": 0, "end": 1, "text": "Шум", "speaker": "UNKNOWN"},
                {"start": 1, "end": 2, "text": "Привет", "speaker": "SPEAKER_01"},
                {"start": 2, "end": 3, "text": "Как дела?", "speaker": "SPEAKER_01"},
                {"start": 3, "end": 4, "text": "Хорошо!", "speaker": "SPEAKER_00"},
            ],
            "speakers": [2, 2], "diarizer": "pyannote", "source": {"name": "test.wav"},
        }
        self.src.write_text(json.dumps(self.doc))
        self.result = self.src.with_suffix(".named.json")

    def name(self, *options):
        return self.run_cli("--name-speakers", self.src, *options)

    def test_short_form_uses_first_appearance_and_preserves_originals(self):
        original = self.src.read_bytes()
        txt = self.src.with_suffix(".txt")
        txt.write_text("Моя правка")
        self.assertEqual(self.name("--speaker", "Анна", "--speaker", "Иван Петров"), 0)
        self.assertNotIn("Привет", self.out.getvalue())
        self.assertEqual(self.src.read_bytes(), original)
        self.assertEqual(txt.read_text(), "Моя правка")
        self.assertEqual(self.extracted, [])
        self.asr.assert_not_called()
        self.diar.assert_not_called()
        data = json.loads(self.result.read_text())
        self.assertEqual(data.pop("speaker_assignments")["SPEAKER_01"]["method"], "manual")
        self.assertEqual(data.pop("speaker_names"), {"SPEAKER_01": "Анна", "SPEAKER_00": "Иван Петров"})
        for seg, name in zip(self.doc["segments"], ["UNKNOWN", "Анна", "Анна", "Иван Петров"]):
            seg["speaker"] = name
        self.assertEqual(data, self.doc)
        self.assertIn("Анна:", self.result.with_suffix(".txt").read_text())
        self.assertIn("[Иван Петров] Хорошо!", self.result.with_suffix(".srt").read_text())

    def test_single_name_leaves_second_voice_untouched(self):
        self.assertEqual(self.name("--speaker", "Анна"), 0)
        self.assertEqual(json.loads(self.result.read_text())["segments"][-1]["speaker"], "SPEAKER_00")

    def test_explicit_selection_and_different_output_directory(self):
        out = self.root / "копия"
        self.assertEqual(self.name("--speaker", "SPEAKER_00=Анна", "-o", out), 0)
        data = json.loads((out / self.result.name).read_text())
        self.assertEqual(data["segments"][1]["speaker"], "SPEAKER_01")
        self.assertEqual(data["segments"][-1]["speaker"], "Анна")
        self.assertFalse(self.result.exists())

    def test_prompt_previews_and_skips(self):
        with patch("builtins.input", side_effect=["", "Анна"]):
            self.assertEqual(self.name(), 0)
        self.assertIn("[00:01] Привет", self.out.getvalue())
        self.assertNotIn("Шум", self.out.getvalue())
        self.assertEqual(json.loads(self.result.read_text())["speaker_names"], {"SPEAKER_00": "Анна"})

    def test_cancel_is_safe(self):
        for responses, code in [(["", ""], 0), (["Анна", EOFError], 130), ([KeyboardInterrupt], 130)]:
            with patch("builtins.input", side_effect=responses):
                self.assertEqual(self.name(), code)
            self.assertEqual(list(self.root.iterdir()), [self.src])

    def test_invalid_names_write_nothing(self):
        for values in [[""], ["A\nB"], ["<i>"], ["UNKNOWN"], ["SPEAKER_99"], ["SPEAKER_99=Иван"],
                       ["А", "Б", "В"], ["А", "А"], ["А", "SPEAKER_00=Б"],
                       ["SPEAKER_01=А", "SPEAKER_01=Б"]]:
            with self.subTest(values=values):
                args = [arg for value in values for arg in ("--speaker", value)]
                self.assertEqual(self.name(*args), 1)
                self.assertEqual(list(self.root.iterdir()), [self.src])

    def test_malformed_data_or_no_speakers(self):
        for change in [{"start": -1}, {"end": 0}, {"start": float("nan")}, {"text": {}},
                       {"speaker": None}, {"speaker": "UNKNOWN"}, {"speaker": []}]:
            self.src.write_text(json.dumps({"segments": [dict(self.doc["segments"][1], **change)]}))
            self.assertEqual(self.name("--speaker", "Анна"), 1)
            self.assertEqual(list(self.root.iterdir()), [self.src])

    def test_conflict_and_concurrent_edit(self):
        other = self.result.with_suffix(".srt")
        other.write_text("Мои субтитры")
        self.assertEqual(self.name("--speaker", "Анна"), 1)
        self.assertEqual(other.read_text(), "Мои субтитры")
        self.assertFalse(self.result.with_suffix(".txt").exists())
        out = self.root / "другая"

        def edit(_):
            self.src.write_text("{}")
            return next(names)

        names = iter(["Анна", "Иван"])
        with patch("builtins.input", side_effect=edit):
            self.assertEqual(self.name("-o", out), 1)
        self.assertEqual(self.src.read_text(), "{}")
        self.assertEqual(list(out.iterdir()), [])
