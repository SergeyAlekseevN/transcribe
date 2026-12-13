"""Private review queue. Save only paths, fingerprints and profile IDs."""
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

from batch import Recording
from speaker_names import examples
from . import embeddings, matching, storage


def queue_path(path):
    return storage.root()/"reviews"/(hashlib.sha256(os.fsencode(path)).hexdigest()+".json")


def enqueue(path, before, suggestions):
    dest = queue_path(path)
    storage.private(dest.parent)
    payload = {"path": str(path), "sha256": before["sha256"],
               "candidates": {k: pid for k, (pid, _) in suggestions.items()}}
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        file = Path(tmp)/"pending"
        with file.open("x", encoding="utf-8") as f:
            json.dump(payload, f)
        file.chmod(0o600)
        os.replace(file, dest)


def decide(voices, suggestions):
    selections = {}
    for label, fragments in voices.items():
        entry = suggestions.get(label)
        print(label)
        for seg in fragments:
            text = " ".join(seg["text"].split())[:120]
            print(f"  {seg['start']:.1f} с  {''.join(c for c in text if c.isprintable())}")
        question = f"Подтвердить «{entry[1]}»? Введи да, другое имя или Enter для пропуска: " if entry else "Имя или Enter для пропуска: "
        value = input(question).strip()
        if not value or value.casefold() in ("нет", "no", "n"):
            continue
        if entry and value.casefold() in ("да", "yes", "y", "д"):
            name, method = entry[1], "confirmed"
        else:
            name, method = storage.checked_name(value), "manual"
        if any(x["name"] == name for x in selections.values()):
            raise ValueError("Одинаковые имена сольют реплики. Проверь метки и добавь уточнение.")
        selections[label] = {"name": name, "method": method}
    return selections


def named_item(path):
    return Recording(path, path.parent, path.parent, result_suffix=".named")


def render(path, doc, before, selections, publish):
    if not selections:
        return
    item = named_item(path)
    item.check_available(False)
    names = {key: value["name"] for key, value in selections.items()}
    segments = [dict(seg, speaker=names.get(seg.get("speaker"), seg.get("speaker"))) for seg in doc["segments"]]
    named = dict(doc, segments=segments, speaker_names=names, speaker_assignments=selections)
    with tempfile.TemporaryDirectory(dir=item.output, prefix=".transcribe-") as tmp:
        publish(item, Path(tmp), named, before)


def suggest(path, doc, before, wav, turns, gallery, publish, batch, auto_name=False):
    named_item(path).check_available(False)
    voices = examples(doc)
    suggestions = matching.rank(embeddings.samples(wav, turns), gallery)
    if auto_name:
        from .quality import enabled
        if enabled(True) and suggestions and set(suggestions) == set(voices):
            selections = {key: {"name": name, "method": "automatic"}
                          for key, (_, name) in suggestions.items()}
            render(path, doc, before, selections, publish)
            return
    enqueue(path, before, suggestions)
    if batch or not sys.stdin.isatty():
        print("Имена ожидают проверки через transcribe --review.")
        return
    render(path, doc, before, decide(voices, suggestions), publish)
    queue_path(path).unlink(missing_ok=True)


def pending(publish):
    from .archive import transcript
    folder = storage.root()/"reviews"
    if not folder.exists():
        print("Очередь пуста.")
        return 0
    storage.private(folder)
    errors = 0
    with storage.store() as db:
        gallery = storage.gallery(db)
    for file in sorted(folder.glob("*.json")):
        try:
            if file.is_symlink() or not file.is_file():
                raise ValueError("Недопустимая ссылка в очереди.")
            row = json.loads(file.read_text(encoding="utf-8"))
            path = Path(row["path"])
            if not path.is_absolute() or queue_path(path) != file:
                raise ValueError("Неверный путь в очереди.")
            if named_item(path).target(".json").is_file():
                file.unlink()
                print(f"Есть именованная копия, пропуск: {path}")
                continue
            before = named_item(path).fingerprint()
            if before["sha256"] != row["sha256"]:
                raise ValueError(f"Расшифровка изменилась: {path}")
            doc = transcript(path)
            print(path)
            action = input("Проверить? [да/позже/убрать] ").strip().casefold()
            if action == "убрать":
                file.unlink()
                continue
            if action in ("да", "д", "y", "yes"):
                candidates = {k: (pid, gallery[pid][0]) for k,pid in row["candidates"].items() if pid in gallery}
                render(path, doc, before, decide(examples(doc), candidates), publish)
            else:
                continue
            file.unlink()
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            print(f"Проверка пропущена: {error}", file=sys.stderr)
            errors += 1
    return int(bool(errors))
