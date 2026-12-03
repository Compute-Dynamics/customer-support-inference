"""A run is a reference run only if its tree is known to be clean.

When git cannot report the state (not a repository, git missing), the state
must be unknown (None), never "clean" (False).
"""

import subprocess

from customer_support_inference.benchmarks.common import git_state


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def _init_repo(path):
    _git(path, "init", "-q")
    _git(path, "config", "user.email", "test@example.com")
    _git(path, "config", "user.name", "test")
    _git(path, "config", "commit.gpgsign", "false")
    (path / "f.txt").write_text("a\n")
    _git(path, "add", "f.txt")
    _git(path, "commit", "-q", "-m", "init")


def test_not_a_repository_is_unknown_not_clean(tmp_path):
    commit, dirty = git_state(tmp_path)
    assert dirty is None
    assert commit is None


def test_clean_repository(tmp_path):
    _init_repo(tmp_path)
    commit, dirty = git_state(tmp_path)
    assert dirty is False
    assert commit


def test_modified_tracked_file_is_dirty(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "f.txt").write_text("b\n")
    _, dirty = git_state(tmp_path)
    assert dirty is True


def test_untracked_files_do_not_make_tree_dirty(tmp_path):
    _init_repo(tmp_path)
    (tmp_path / "new_run.json").write_text("{}")
    _, dirty = git_state(tmp_path)
    assert dirty is False
