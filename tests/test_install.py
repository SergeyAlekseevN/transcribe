"""Run the real shell entry points with a disposable local git remote and fake pip."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class InstallerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        self.origin = self.home / "remote"
        self.dest = self.home / "install"
        self.bin = self.home / "bin"
        self.bin.mkdir()
        self.link = self.bin / "transcribe"
        self.env = {
            "HOME": str(self.home), "PATH": str(self.bin) + os.pathsep + os.environ["PATH"],
            "TRANSCRIBE_CI": "1", "TRANSCRIBE_REPO_URL": str(self.origin),
            "TRANSCRIBE_INSTALL_DIR": str(self.dest), "TRANSCRIBE_BIN_DIR": str(self.bin),
            "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull, "LC_ALL": "C",
        }
        self.script("uname", 'case "$1" in -s) echo Darwin;; -m) echo arm64;; esac')
        self.script("brew", "exit 42")
        self.script("ffmpeg", "exit 42")
        self.script("python3.13", """
case "$1" in
    -c) echo 3.13 ;;
    --version) echo 'Python 3.13' ;;
    -m)
        test "$2" = venv
        mkdir -p "$3/bin"
        touch "$3/pyvenv.cfg"
        cp "$0" "$3/bin/python"
        printf '#!/bin/bash\\nexit 0\\n' > "$3/bin/pip"
        chmod +x "$3/bin/pip" ;;
esac""")
        self.origin.mkdir()
        self.run_cmd("git", "init", "--initial-branch=main", self.origin)
        for name in ["install.sh", "setup.sh", "transcribe", "uninstall.sh", ".gitignore"]:
            shutil.copy2(ROOT / name, self.origin)
        (self.origin / "transcribe.py").write_text("# fixture\n")
        self.commit()
        self.run_cmd("git", "-C", self.origin, "tag", "v1.0.0")

    def script(self, name, body):
        path = self.bin / name
        path.write_text("#!/bin/bash\nset -eu\n" + body + "\n")
        path.chmod(0o755)

    def run_cmd(self, *args, ok=True):
        res = subprocess.run(args, cwd=self.home, env=self.env, capture_output=True,
                             text=True, timeout=15, stdin=subprocess.DEVNULL)
        self.assertEqual(res.returncode == 0, ok, res.stdout + res.stderr)
        return res.stdout

    def commit(self):
        self.run_cmd("git", "-C", self.origin, "add", ".")
        self.run_cmd("git", "-C", self.origin, "-c", "user.name=Test",
                     "-c", "user.email=test@example.invalid", "commit", "-m", "fixture")

    def install(self, ok=True):
        self.run_cmd("bash", ROOT / "install.sh", ok=ok)

    def test_lifecycle(self):
        self.install()
        self.assertTrue(self.link.is_symlink())
        self.assertTrue((self.dest / ".venv/nemotron/bin/python").is_file())
        self.assertEqual((self.dest / ".env").stat().st_mode & 0o777, 0o600)
        (self.origin / "new.txt").write_text("upgrade")
        self.commit()
        self.run_cmd(self.link, "--update")
        self.assertEqual((self.dest / "new.txt").read_text(), "upgrade")
        self.install()
        self.run_cmd(self.link, "--uninstall")
        self.assertFalse(self.link.is_symlink())
        self.assertFalse(self.dest.exists())

    def test_dirty_copy_protected(self):
        self.install()
        code = self.dest / "transcribe.py"
        code.write_text("custom")
        self.install(ok=False)
        for flag in ("--update", "--uninstall"):
            self.run_cmd(self.link, flag, ok=False)
        self.assertEqual(code.read_text(), "custom")
        self.assertTrue(self.link.is_symlink())

    def test_staged_change_hidden_by_restored_worktree(self):
        self.install()
        code = self.dest / "transcribe.py"
        original = code.read_bytes()
        code.write_text("only in index\n")
        self.run_cmd("git", "-C", self.dest, "add", "transcribe.py")
        code.write_bytes(original)
        self.run_cmd("git", "-C", self.dest, "diff", "--quiet", "HEAD", "--")

        for cmd in [("bash", ROOT / "install.sh"), (self.link, "--update"),
                    (self.link, "--uninstall")]:
            with self.subTest(command=cmd[-1]):
                self.run_cmd(*cmd, ok=False)
                self.assertTrue(self.link.is_symlink())
                self.assertEqual(code.read_bytes(), original)
                staged = self.run_cmd("git", "-C", self.dest, "show", ":transcribe.py")
                self.assertEqual(staged, "only in index\n")

    def test_custom_env_preserved(self):
        self.install()
        env = self.dest / ".env"
        for value in ["export HF_TOKEN=hf_fixture\nUSER_NOTE=custom\n",
                      "USER_NOTE=custom\nexport HF_TOKEN=hf_fixture\n",
                      "export HF_TOKEN=hf_one\nexport HF_TOKEN=hf_two\n",
                      "export HF_TOKEN=hf_fixture # custom\n", "USER_NOTE=custom\n", ""]:
            env.write_text(value)
            self.run_cmd(self.link, "--uninstall", ok=False)
            self.assertTrue(self.link.is_symlink())
            self.assertEqual(env.read_text(), value)

    def test_env_symlink_is_not_installer_owned(self):
        self.install()
        env = self.dest / ".env"
        other = self.home / "config"
        env.rename(other)
        env.symlink_to(other)
        self.run_cmd(self.link, "--uninstall", ok=False)
        self.assertTrue(env.is_symlink())
        self.assertTrue(self.link.is_symlink())

    def test_plain_token_allows_uninstall(self):
        self.install()
        (self.dest / ".env").write_text("export HF_TOKEN=hf_fixture\n")
        self.run_cmd(self.link, "--uninstall")
        self.assertFalse(self.dest.exists())

    def test_foreign_link(self):
        self.install()
        self.link.unlink()
        self.link.symlink_to(self.home / "another")
        self.install(ok=False)
        self.run_cmd("bash", ROOT / "uninstall.sh", ok=False)
        self.assertTrue(self.link.is_symlink())
        self.assertTrue(self.dest.exists())

    def test_ignore_does_not_mean_disposable(self):
        self.install()
        original = self.dest / "speech.wav"
        original.write_bytes(b"original")
        self.run_cmd(self.link, "--uninstall", ok=False)
        self.assertEqual(original.read_bytes(), b"original")

    def test_commit_only_reachable_by_tag_survives(self):
        self.install()
        git = ("git", "-C", self.dest)
        commit = self.run_cmd(*git, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                              "commit-tree", "HEAD^{tree}", "-p", "HEAD", "-m", "unique").strip()
        self.run_cmd(*git, "tag", "local-only", commit)
        self.run_cmd(self.link, "--uninstall", ok=False)
        self.assertEqual(self.run_cmd(*git, "rev-parse", "local-only").strip(), commit)
        self.assertTrue(self.link.is_symlink())

    def test_linked_worktree_metadata_blocks_removal(self):
        self.install()
        metadata = self.dest / ".git/worktrees/other"
        metadata.mkdir(parents=True)
        (metadata / "HEAD").write_text(self.run_cmd("git", "-C", self.dest, "rev-parse", "HEAD"))
        (metadata / "gitdir").write_text(str(self.home / "unmounted/.git") + "\n")
        self.run_cmd(self.link, "--uninstall", ok=False)
        self.assertTrue(metadata.is_dir())
        self.assertTrue(self.link.is_symlink())

    def test_unmanaged_checkout(self):
        self.env["TRANSCRIBE_INSTALL_DIR"] = str(self.origin)
        self.run_cmd("bash", ROOT / "uninstall.sh", ok=False)
        self.assertTrue(self.origin.is_dir())

    def test_default_does_not_store_token_or_run_wizard(self):
        self.env.pop("TRANSCRIBE_CI")
        self.env.update(HF_TOKEN="fixture")
        self.script("curl", "exit 42")
        self.install()
        self.assertFalse((self.dest / ".env").exists())
        self.run_cmd(self.link, "--uninstall")
        self.assertFalse(self.dest.exists())

    def test_nemotron_environment_cannot_be_a_symlink(self):
        self.install()
        env = self.dest / ".venv/nemotron"
        other = self.home / "other"
        env.rename(other)
        env.symlink_to(other)
        self.run_cmd("bash", self.dest / "setup.sh", ok=False)
        self.assertTrue(env.is_symlink())
