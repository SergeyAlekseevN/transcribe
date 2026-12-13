import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from profiles import storage, transfer, embeddings, cli


def sample(i=0):
    v = [0.0] * storage.DIM
    v[i] = 1.0
    return (v, 5.0, 0.9)


class ProfileCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, TRANSCRIBE_DATA_DIR=str(self.root))
        env.start()
        self.addCleanup(env.stop)


class ProfileTests(ProfileCase):
    def test_store_and_duplicate(self):
        with storage.store(create=True) as db:
            pid = storage.add(db, "Иван", [sample()])
        with self.assertRaises(ValueError), storage.store() as db:
            storage.add(db, "Иван", [sample(1), sample()], pid)
        with storage.store() as db:
            self.assertEqual(len(storage.gallery(db)[pid][1]), 1)
            self.assertEqual(storage.database().stat().st_mode & 0o777, 0o600)
            self.assertEqual(storage.lookup(db, "Иван")[0], pid)

    def test_homonyms_and_deletion(self):
        with storage.store(True) as db:
            pid = storage.add(db, "A", [sample(), sample(1)])
            storage.add(db, "A", [sample(2)])
            with self.assertRaisesRegex(ValueError, "ID"):
                storage.lookup(db, "A")
        with patch("builtins.input", return_value="да"):
            cli.main(["remove-sample", pid, "2"], None)
            cli.main(["rename", pid, "Б"], None)
            cli.main(["remove", "Б"], None)
        with storage.store() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM samples").fetchone()[0], 1)

    def test_corrupt_or_linked_store(self):
        db = storage.database()
        db.parent.mkdir(mode=0o700)
        db.symlink_to(self.root/"other")
        with self.assertRaises((ValueError, OSError)), storage.store(True):
            pass
        self.assertFalse((self.root/"other").exists())

    def test_overlap_and_adjacent(self):
        self.assertEqual(embeddings.intervals([(0,2,"a"),(2.1,4,"a")]), [(0,4,"a")])
        self.assertEqual(embeddings.intervals([(0,5,"a"),(2,3,"b")]), [(0,5,None)])

    def test_reject_enrollment(self):
        src = self.root/"foo.wav"
        src.touch()
        with patch("models.nemotron_turns", return_value=[(1,5,"A")]), \
                patch("profiles.embeddings.samples", return_value={"A":[sample()]}), \
                patch("builtins.input", return_value="нет"):
            cli.main(["add", "Anna", str(src)], lambda *_: None)
        with storage.store() as db:
            self.assertFalse(storage.gallery(db))

    @unittest.skipUnless(importlib.util.find_spec("cryptography"), "requires project dependencies")
    def test_encrypted_round_trip(self):
        out = self.root/"secret.enc"
        with storage.store(True) as db, patch("getpass.getpass", return_value="sample-long-password"):
            pid = storage.add(db, "Мария", [sample()])
            transfer.export_profiles(db, out)
            self.assertNotIn(pid.encode(), out.read_bytes())
            with self.assertRaises(FileExistsError):
                transfer.export_profiles(db, out)
            db.execute("DELETE FROM people")
            with patch("getpass.getpass", return_value="wrong"), self.assertRaises(ValueError):
                transfer.import_profiles(db, out)
            self.assertFalse(storage.gallery(db))
            transfer.import_profiles(db, out)
            self.assertEqual(storage.lookup(db, "Мария")[0], pid)
            with self.assertRaises(ValueError):
                transfer.import_profiles(db, out)
