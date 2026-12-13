"""Password-encrypted, authenticated profile transfer between Macs."""
import getpass
import hashlib
import json
import os

from .storage import MODEL, add

HEADER = b"TRANSCRIBE-PROFILES-1"
LIMIT = 64 * 1024 * 1024


def cipher(password, salt):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    key = hashlib.scrypt(password.encode(), salt=salt, n=2**15, r=8, p=1, dklen=32, maxmem=64*1024**2)
    return AESGCM(key)


def export_profiles(db, path):
    profiles = []
    for pid, name in db.execute("SELECT id,name FROM people"):
        rows = db.execute("SELECT vector,duration,quality,model FROM samples WHERE person=?", (pid,))
        samples = []
        for vector, duration, quality, model in rows:
            if model != MODEL:
                raise ValueError("Несовместимая модель профиля.")
            samples.append([json.loads(vector), duration, quality])
        profiles.append([pid, name, samples])
    password = getpass.getpass("Пароль для экспорта (минимум 12 символов): ")
    if len(password) < 12 or password != getpass.getpass("Повтори пароль: "):
        raise ValueError("Пароль слишком короткий или не совпал.")
    salt, nonce = os.urandom(16), os.urandom(12)
    raw = json.dumps([MODEL, profiles], allow_nan=False).encode()
    data = HEADER + salt + nonce + cipher(password, salt).encrypt(nonce, raw, HEADER)
    if len(data) > LIMIT:
        raise ValueError("Превышен размер архива.")
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
        f.write(data)


def import_profiles(db, path):
    from cryptography.exceptions import InvalidTag
    with path.open("rb") as f:
        data = f.read(LIMIT + 1)
    if not data.startswith(HEADER) or not len(HEADER)+44 <= len(data) <= LIMIT:
        raise ValueError("Неизвестный формат или размер архива.")
    body = data[len(HEADER):]
    try:
        raw = cipher(getpass.getpass("Пароль архива: "), body[:16]).decrypt(body[16:28], body[28:], HEADER)
        model, profiles = json.loads(raw)
        if model != MODEL:
            raise ValueError("Несовместимая версия модели в архиве.")
        for pid, name, samples in profiles:
            if db.execute("SELECT 1 FROM people WHERE id=?", (pid,)).fetchone():
                raise ValueError("Конфликт ID профилей. Импорт отменён.")
            add(db, name, samples, pid)
    except (InvalidTag, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError("Неверный пароль или повреждённый архив.") from exc
