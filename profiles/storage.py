"""Private SQLite store. Embeddings never go into transcript JSON."""
import hashlib
import json
import math
import os
import re
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path

MODEL = "wespeaker-resnet34-lm:837717ddb9ff5507820346191109dc79c958d614"
DIM = 256


def root():
    return Path(os.environ.get("TRANSCRIBE_DATA_DIR", "~/.local/share/transcribe")).expanduser().absolute()


def database():
    return root() / "profiles/profiles.sqlite3"


def private(folder):
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    stat = folder.lstat()
    if folder.is_symlink() or stat.st_uid != os.getuid() or stat.st_mode & 0o077:
        raise ValueError(f"Проверь владельца и права 700 у каталога {folder}")


@contextmanager
def store(create=False):
    path = database()
    if create:
        private(path.parent)
        if not path.exists():
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    if not path.is_file():
        raise ValueError("Профилей пока нет. Добавь первый через --profiles add.")
    private(path.parent)
    stat = path.lstat()
    if path.is_symlink() or stat.st_nlink != 1 or stat.st_uid != os.getuid() or stat.st_mode & 0o077:
        raise ValueError("Нужна личная база без ссылок с правами 600.")
    db = sqlite3.connect(path.as_uri() + "?mode=rw", uri=True)
    try:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version == 0 and create and not db.execute("SELECT 1 FROM sqlite_master").fetchone():
            db.executescript("""
                BEGIN IMMEDIATE;
                CREATE TABLE people(id TEXT PRIMARY KEY, name TEXT NOT NULL,
                    created TEXT DEFAULT CURRENT_TIMESTAMP, updated TEXT DEFAULT CURRENT_TIMESTAMP);
                CREATE TABLE samples(id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person TEXT REFERENCES people(id) ON DELETE CASCADE NOT NULL,
                    model TEXT NOT NULL, vector TEXT NOT NULL, duration REAL NOT NULL,
                    quality REAL NOT NULL, digest TEXT UNIQUE NOT NULL);
                PRAGMA user_version=1;
                COMMIT;
            """)
        elif version != 1:
            raise ValueError("Неизвестная версия профилей. Сохрани исходную базу.")
        with db:
            yield db
    finally:
        db.close()


def checked_name(name):
    name = name.strip()
    if (not name or len(name) > 100 or not name.isprintable() or any(c in name for c in "[]<>")
            or name == "UNKNOWN" or re.fullmatch(r"SPEAKER_[0-9]+", name)):
        raise ValueError("Укажи имя без меток, угловых и квадратных скобок.")
    return name


def lookup(db, key, optional=False):
    rows = db.execute("SELECT id,name FROM people WHERE id=? OR name=?", (key, key)).fetchall()
    if len(rows) > 1:
        raise ValueError("Несколько людей с таким именем. Укажи ID из --profiles list.")
    if not rows and not optional:
        raise ValueError("Профиль не найден.")
    return rows[0] if rows else None


def add(db, name, samples, person=None):
    person = person or str(uuid.uuid4())
    if str(uuid.UUID(person)) != person or not samples:
        raise ValueError("Некорректный профиль.")
    if not db.execute("SELECT 1 FROM people WHERE id=?", (person,)).fetchone():
        db.execute("INSERT INTO people(id,name) VALUES (?,?)", (person, checked_name(name)))
    for vector, duration, quality in samples:
        if (len(vector) != DIM or not all(type(x) in (int, float) and -1 <= x <= 1 for x in vector)
                or not math.isclose(sum(x*x for x in vector), 1, abs_tol=1e-4)
                or not 0 < duration <= 60 or not 0 <= quality <= 1):
            raise ValueError("Неверный вектор или качество образца.")
        data = json.dumps(vector, allow_nan=False)
        digest = hashlib.sha256(data.encode()).hexdigest()
        if db.execute("SELECT 1 FROM samples WHERE digest=?", (digest,)).fetchone():
            raise ValueError("Образец уже добавлен. Повторная запись отменена.")
        db.execute("INSERT INTO samples(person,model,vector,duration,quality,digest) VALUES(?,?,?,?,?,?)",
                   (person, MODEL, data, duration, quality, digest))
    db.execute("UPDATE people SET updated=CURRENT_TIMESTAMP WHERE id=?", (person,))
    return person


def gallery(db):
    result = {}
    for pid, name, model, data in db.execute(
            "SELECT person,name,model,vector FROM samples JOIN people ON people.id=samples.person"):
        if model != MODEL:
            raise ValueError("Другая версия модели профилей. Нужна миграция.")
        result.setdefault(pid, (name, []))[1].append(json.loads(data))
    return result


def preferences():
    """Optional opt-out. Configuration never enables hands-free naming."""
    config = Path(os.environ.get("XDG_CONFIG_HOME", "~/.config")).expanduser()/"transcribe/config.toml"
    if not config.is_file():
        return True
    import tomllib
    with config.open("rb") as file:
        settings = tomllib.load(file).get("profiles", {})
    if not isinstance(settings, dict) or type(settings.get("enabled", True)) is not bool:
        raise ValueError("В config.toml параметр profiles.enabled должен быть true или false.")
    return settings.get("enabled", True)
