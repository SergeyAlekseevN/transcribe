"""Generate a tap formula for a specific version after verifying the source archive."""
import hashlib
import re
import sys
import tarfile
from pathlib import Path

archive = Path(sys.argv[1])
tag = sys.argv[2]
if not re.fullmatch(r"v\d+\.\d+\.\d+", tag):
    raise SystemExit("Нужен стабильный тег vX.Y.Z")
with tarfile.open(archive, "r:gz") as tar:
    version = tar.extractfile(f"transcribe-{tag[1:]}/version.py").read().decode()
    if f'VERSION = "{tag[1:]}"' not in version.splitlines():
        raise SystemExit("Тег и версия архива не совпадают")
source = Path(__file__).with_name("transcribe.rb.in").read_text()
print(source.replace("@VERSION@", tag[1:]).replace("@SHA256@", hashlib.sha256(archive.read_bytes()).hexdigest()), end="")
