"""Resolve audio using the source fingerprint, never an arbitrary path from JSON."""
import json
import tempfile
import subprocess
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


def identify(argv, extract, publish):
    import argparse
    import sqlite3
    import sys
    from collections import Counter
    from . import review, storage

    p = argparse.ArgumentParser(prog="transcribe --identify", allow_abbrev=False,
                                description="Найти имена в старых расшифровках без распознавания текста")
    p.add_argument("input", type=Path, help="Один JSON или папка с расшифровками")
    p.add_argument("--audio", type=Path, help="Явно выбранный исходник одного JSON")
    p.add_argument("--dry-run", action="store_true", help="Только проверить очередь")
    args = p.parse_args(argv)
    root = args.input.expanduser().absolute()
    if root.is_symlink() or not (root.is_file() or root.is_dir()):
        raise ValueError("Укажи существующую папку или файл JSON без ссылки.")
    directory = root.is_dir()
    if directory and args.audio:
        p.error("--audio доступен только для одного JSON")
    if not directory and (root.suffix.lower() != ".json" or root.name.endswith(".named.json")):
        p.error("Укажи исходный JSON без имён")
    files = root.rglob("*.json") if directory else [root]
    gallery = {}
    if not args.dry_run:
        with storage.store() as db:
            gallery = storage.gallery(db)
        if not gallery:
            raise ValueError("Сначала добавь профиль через --profiles add.")
    counts = Counter()
    for path in files:
        if path.name.endswith(".named.json") or path.is_symlink() or not path.is_file():
            continue
        if directory and any(part.startswith(".") for part in path.relative_to(root).parts):
            continue
        try:
            item = review.named_item(path)
            before = item.fingerprint()
            doc = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(doc, dict) or "segments" not in doc:
                if directory:
                    continue
                raise ValueError("Не найден массив segments.")
            if doc.get("diarization") is False or not doc["segments"]:
                counts["без голосов"] += 1
                continue
            if "speaker_names" in doc or any(item.target(ext).exists() for ext in item.extensions(False)):
                counts["уже подписано или есть копии"] += 1
                continue
            examples(doc)
            item.check_available(False)
            source = audio_path(path, doc, args.audio)
            if args.dry_run:
                print(f"К обработке: {path}")
                counts["доступно"] += 1
                continue
            with prepared(source, extract) as wav:
                if item.fingerprint() != before:
                    raise ValueError("Расшифровка изменилась во время чтения.")
                review.suggest(path, doc, before, wav, turns(doc), gallery, publish, directory)
                counts["обработано"] += 1
        except FileNotFoundError as exc:
            print(f"{path}: {exc}", file=sys.stderr)
            counts["нет исходника"] += 1
        except (OSError, ValueError, TypeError, ImportError, RuntimeError, subprocess.CalledProcessError, sqlite3.Error) as exc:
            print(f"{path}: {exc}", file=sys.stderr)
            counts["ошибок"] += 1
    print("Итог:", dict(counts))
    return int(bool(counts["ошибок"] or counts["нет исходника"]))
