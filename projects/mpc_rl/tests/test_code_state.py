"""Regression checks for the RSL-RL code snapshot used by train.py."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import git

from rsl_rl.utils import store_code_state


class CodeStateTest(unittest.TestCase):
    def test_git_diff_round_trips_non_utf8_bytes_and_unicode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo_path = root / "source"
            repo = git.Repo.init(repo_path)
            source = repo_path / "weights.txt"
            source.write_bytes(b"before\n")
            repo.index.add([source.name])
            actor = git.Actor("Test", "test@example.invalid")
            repo.index.commit("initial", author=actor, committer=actor)
            source.write_bytes("质心 MPC 权重\n".encode("utf-8") + b"raw bytes: \xd7\xff\n")
            expected = (f"--- git status ---\n{repo.git.status()} \n\n\n"
                        f"--- git diff ---\n{repo.git.diff(repo.head.commit.tree)}").encode(
                            "utf-8", errors="surrogateescape")
            for leftover in (False, True):
                with self.subTest(empty_file_from_failed_write=leftover):
                    log_dir = root / ("retry" if leftover else "fresh")
                    snapshot = log_dir / "git/source.diff"
                    if leftover:
                        snapshot.parent.mkdir(parents=True)
                        snapshot.touch()
                    paths = store_code_state(log_dir, [str(source)])
                    self.assertEqual(paths, [str(snapshot)])
                    self.assertEqual(snapshot.read_bytes(), expected)
                    self.assertIn(b"\xd7\xff", snapshot.read_bytes())
                    self.assertIn("质心 MPC 权重".encode("utf-8"), snapshot.read_bytes())
                    # A complete snapshot remains unchanged on repeated calls.
                    source.write_bytes(b"another edit\n")
                    self.assertEqual(store_code_state(log_dir, [str(source)]), [])
                    self.assertEqual(snapshot.read_bytes(), expected)
                    source.write_bytes("质心 MPC 权重\n".encode("utf-8") + b"raw bytes: \xd7\xff\n")

    def test_diff_command_failure_does_not_create_an_empty_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch("rsl_rl.utils.utils.git.Repo") as repo:
                repo.return_value.working_dir = str(Path(tmp) / "source")
                repo.return_value.git.diff.side_effect = RuntimeError("diff failed")
                with self.assertRaisesRegex(RuntimeError, "diff failed"):
                    store_code_state(tmp, [tmp])
                self.assertFalse((Path(tmp) / "git/source.diff").exists())


if __name__ == "__main__":
    unittest.main()
