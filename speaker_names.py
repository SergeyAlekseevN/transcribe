"""Name speakers in an existing transcript without accessing the recording."""

import argparse
import json
import re
import tempfile
from pathlib import Path

from batch import Recording


def examples(data):
    if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
        raise ValueError("Нужен JSON из transcribe с массивом segments.")
    voices = {}
    for i, seg in enumerate(data["segments"], 1):
        if not isinstance(seg, dict) or not isinstance(seg.get("text"), str):
            raise ValueError(f"Неверный текст сегмента {i}.")
        start, end = seg.get("start"), seg.get("end")
        if not all(type(t) in (int, float) and 0 <= t < 1e12
                   for t in (start, end)) or end < start:
            raise ValueError(f"Неверное время сегмента {i}.")
        label = seg.get("speaker")
        if label in (None, "UNKNOWN"):
            continue
        if not isinstance(label, str) or not re.fullmatch(r"SPEAKER_[0-9]+", label):
            raise ValueError(f"Неверная метка сегмента {i}. Укажи исходный JSON без имён.")
        samples = voices.setdefault(label, [])
        if len(samples) < 2:
            samples.append(seg)
    if not voices:
        raise ValueError("Нет меток спикеров. Нужна расшифровка с разделением голосов.")
    return voices


def prompt(voices):
    for label, samples in voices.items():
        print(label)
        for seg in samples:
            minutes, seconds = divmod(int(seg["start"]), 60)
            text = " ".join(seg["text"].split())[:120]
            print(f"  [{minutes:02d}:{seconds:02d}] {''.join(c for c in text if c.isprintable())}")
        name = input("Имя (Enter – оставить метку): ").strip()
        if name:
            yield label, name


def assignments(voices, values):
    if not values:
        yield from prompt(voices)
    elif all("=" in value for value in values):
        for value in values:
            label, name = value.split("=", 1)
            yield label.strip(), name
    elif any("=" in value for value in values):
        raise ValueError("Выбери один способ для всех имён – по порядку или по меткам.")
    elif len(values) > len(voices):
        raise ValueError(f"Имен больше, чем голосов в записи ({len(voices)}).")
    else:
        yield from zip(voices, values)


def apply_names(data, values):
    voices = examples(data)
    names = {}
    for label, value in assignments(voices, values):
        if label not in voices:
            raise ValueError(f"Неизвестная метка. Доступны {', '.join(voices)}.")
        if label in names:
            raise ValueError(f"Для {label} уже задано имя.")
        name = value.strip()
        if (not name or not name.isprintable() or any(c in name for c in "[]<>")
                or name == "UNKNOWN" or re.fullmatch(r"SPEAKER_[0-9]+", name)):
            raise ValueError("Укажи непустое имя без скобок [] и <>, меток и управляющих символов.")
        if name in names.values():
            raise ValueError("Одинаковые имена сольют реплики. Добавь фамилию или инициал.")
        names[label] = name
    if not names:
        return False
    data["speaker_names"] = names
    data["speaker_assignments"] = {key: {"name": name, "method": "manual"} for key, name in names.items()}
    for seg in data["segments"]:
        label = seg.get("speaker")
        seg["speaker"] = names.get(label, label)
    return True


def main(argv, publish):
    p = argparse.ArgumentParser(
        prog="transcribe --name-speakers", allow_abbrev=False,
        description="Создать копии TXT, SRT и JSON с именами. Без --speaker покажу реплики и спрошу имена.",
    )
    p.add_argument("input", type=Path, metavar="JSON", help="Исходная расшифровка с метками спикеров")
    p.add_argument("--speaker", action="append", metavar="ИМЯ",
                   help="Повторяй в порядке появления голосов или укажи метки, например SPEAKER_00=Анна")
    p.add_argument("-o", "--output-dir", type=Path, help="Куда сохранить копии (по умолчанию рядом с JSON)")
    args = p.parse_args(argv)
    source = args.input.expanduser().resolve()
    if not source.is_file() or source.suffix.lower() != ".json":
        raise ValueError(f"Укажи существующий JSON из transcribe: {source}")
    out = (args.output_dir or source.parent).expanduser().absolute()
    item = Recording(source, out, out, result_suffix=".named")
    item.check_available(False)
    before = item.fingerprint()
    data = json.loads(source.read_text(encoding="utf-8"))
    if not apply_names(data, args.speaker):
        print("Имена не заданы. Файлы не созданы.")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out, prefix=".transcribe-") as tmp:
        publish(item, Path(tmp), data, before)
    for label, name in data["speaker_names"].items():
        print(f"{label} → {name}")
    return 0
