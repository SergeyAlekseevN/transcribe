import subprocess
import shutil
import tempfile
import unittest
from pathlib import Path


class Installation(unittest.TestCase):
    def test_brew_never_calls_git_or_uninstaller(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            launcher = root / "transcribe"
            shutil.copy2(Path(__file__).resolve().parents[1] / "transcribe", launcher)
            (root / ".homebrew").touch()
            for flag, action in [("--update", "upgrade"), ("--uninstall", "uninstall")]:
                result = subprocess.run([launcher, flag], text=True, capture_output=True)
                self.assertEqual(result.returncode, 1)
                self.assertIn(f"brew {action} transcribe", result.stderr)
                self.assertTrue(launcher.exists())
