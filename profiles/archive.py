"""Resolve audio using the source fingerprint, never an arbitrary path from JSON."""
import json
import tempfile
from pathlib import Path
from contextlib import contextmanager

from batch import Recording
from speaker_names import examples


def transcript(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError("Нужен обычный файл расшифровки.")
    doc = json.loads(path.read_text(encoding="utf-8"))
    examples(doc)
    return doc


def audio_path(path, doc, override=None):
    info = doc.get("source") or {}
    if not isinstance(info, dict):
        raise ValueError("Неверные сведения об исходной записи.")
    name = info.get("name")
    candidates = []
    if override:
        candidates = [override.expanduser().absolute()]
    elif isinstance(name, str) and name and Path(name).name == name:
        candidates = [path.parent/name]
        if path.parent.name == "transcripts":
            candidates.append(path.parent.parent/name)
        elif path.parent.name == "transcript":
            candidates.append(path.parent.parent/"audio"/name)
    for audio in candidates:
        if audio.is_symlink() or not audio.is_file():
            continue
        digest = info.get("sha256")
        if digest and Recording(audio, path.parent, path.parent).fingerprint()["sha256"] != digest:
            raise ValueError("Исходник не совпадает с SHA-256 расшифровки.")
        if not digest and not override:
            raise ValueError("У старого JSON нет SHA-256. Подтверди исходный файл через --audio.")
        return audio
    wav = path.with_suffix(".wav")
    if not override and wav.is_file() and not wav.is_symlink() and wav.name != name:
        expected = doc.get("wav_sha256")
        if expected and Recording(wav, path.parent, path.parent).fingerprint()["sha256"] == expected:
            return wav
        raise ValueError("Для старого WAV явно укажи --audio и проверь его связь с JSON.")
    raise FileNotFoundError("Аудио не найдено. Укажи --audio с путём к исходнику.")


@contextmanager
def prepared(source, extract):
    with tempfile.TemporaryDirectory(prefix="transcribe-voice-") as folder:
        wav = Path(folder)/"audio.wav"
        extract(source, wav)
        yield wav


def turns(doc):
    return [(s["start"], s["end"], s.get("speaker")) for s in doc["segments"]]
