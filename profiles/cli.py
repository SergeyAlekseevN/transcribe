"""Explicit enrollment and management, independent of naming a transcript."""
import argparse
from pathlib import Path

import models
from . import archive, embeddings, storage, transfer


def confirmed(prompt):
    return input(prompt + " [да/нет] ").strip().casefold() in ("да", "yes", "y", "д")


def enroll(args, extract):
    src = args.file.expanduser().absolute()
    name = storage.checked_name(args.name)
    if not src.is_file():
        raise FileNotFoundError(src)
    label = args.speaker
    if src.suffix.lower() == ".json":
        doc = archive.transcript(src)
        source = archive.audio_path(src, doc, args.audio)
        turns = archive.turns(doc)
    else:
        if args.audio:
            raise ValueError("--audio применяется только к JSON.")
        source, turns = src, None
    with archive.prepared(source, extract) as wav:
        if turns is None:
            turns = models.nemotron_turns(wav)
        labels = list(dict.fromkeys(k for _, _, k in turns if k and k != "UNKNOWN"))
        if not labels:
            raise ValueError("Нет голоса для добавления.")
        if not label and len(labels) == 1:
            label = labels[0]
        if not label:
            for k in labels:
                first = next(t for t in turns if t[2] == k)
                print(f"{k} с {first[0]:.1f} с")
            label = input("Выбери метку спикера: ").strip()
        if label not in labels:
            raise ValueError("Нет такой метки. Доступны " + ", ".join(labels))
        samples = embeddings.samples(wav, turns, only=label).get(label, [])
    if not samples:
        raise ValueError("Нет пригодных фрагментов. Нужна чистая речь одного человека от 2,2 с.")
    with storage.store(create=True) as db:
        existing = None if args.new else storage.lookup(db, name, optional=True)
        pid = None
        if existing:
            pid, name = existing
            baseline = storage.gallery(db)[pid][1]
        else:
            baseline = []
        for vector, _, _ in samples:
            if baseline and max(sum(a*b for a,b in zip(vector, other)) for other in baseline) < 0.4:
                raise ValueError("Образцы слишком различаются. Проверь спикера и выбери более чистую запись.")
            baseline = [*baseline, vector]
        action = "Дополнить" if pid else "Создать"
        if confirmed(f"{action} профиль «{name}» из {label}, фрагментов {len(samples)}?"):
            print("ID", storage.add(db, name, samples, pid))
        else:
            print("Добавление отменено.")


def main(argv, extract):
    p = argparse.ArgumentParser(prog="transcribe --profiles", description="Локальные голосовые профили")
    sub = p.add_subparsers(dest="command", required=True)
    add = sub.add_parser("add", help="Добавить образец из аудио или JSON")
    add.add_argument("name")
    add.add_argument("file", type=Path)
    add.add_argument("--speaker", help="Метка SPEAKER_XX")
    add.add_argument("--audio", type=Path)
    add.add_argument("--new", action="store_true", help="Создать отдельный профиль для тёзки")
    sub.add_parser("prepare", help="Подготовить локальную модель WeSpeaker")
    sub.add_parser("list", help="Показать все профили")
    for command in ("show", "remove", "remove-sample", "rename"):
        parser = sub.add_parser(command)
        parser.add_argument("person", help="Имя или ID")
        if command == "rename":
            parser.add_argument("name")
        if command == "remove-sample":
            parser.add_argument("sample", type=int)
    for command in ("export", "import"):
        sub.add_parser(command).add_argument("file", type=Path)
    args = p.parse_args(argv)
    cmd = args.command
    models.configure_cache()
    if cmd == "prepare":
        print(embeddings.weights(download=True))
        return 0
    if cmd == "add":
        enroll(args, extract)
        return 0
    if cmd == "list" and not storage.database().exists():
        print("Профилей нет.")
        return 0
    with storage.store(create=cmd == "import") as db:
        if cmd == "list":
            for row in db.execute("SELECT people.id,name,count(samples.id),round(sum(duration),1) "
                                  "FROM people JOIN samples ON people.id=person GROUP BY people.id ORDER BY name"):
                print(f"{row[0]}  {row[1]}  ·  {row[2]} обр.  ·  {row[3]} с")
        elif cmd == "export":
            transfer.export_profiles(db, args.file.expanduser())
        elif cmd == "import":
            transfer.import_profiles(db, args.file.expanduser())
        else:
            pid, name = storage.lookup(db, args.person)
            if cmd == "show":
                print(pid, name)
                for row in db.execute("SELECT id,duration,quality FROM samples WHERE person=?", (pid,)):
                    print(f"№{row[0]}  {row[1]:.1f} с  контраст речи {row[2]:.2f}")
            elif cmd == "rename":
                db.execute("UPDATE people SET name=?, updated=CURRENT_TIMESTAMP WHERE id=?",
                           (storage.checked_name(args.name), pid))
            elif cmd == "remove" and confirmed(f"Удалить профиль «{name}» и все его образцы?"):
                db.execute("DELETE FROM people WHERE id=?", (pid,))
            elif cmd == "remove-sample":
                if db.execute("SELECT count(*) FROM samples WHERE person=?", (pid,)).fetchone()[0] <= 1:
                    raise ValueError("Это последний образец. Удали профиль через remove.")
                if confirmed(f"Удалить образец №{args.sample} у «{name}»?"):
                    if not db.execute("DELETE FROM samples WHERE person=? AND id=?", (pid, args.sample)).rowcount:
                        raise ValueError("Образец не найден.")
                    db.execute("UPDATE people SET updated=CURRENT_TIMESTAMP WHERE id=?", (pid,))
    return 0
