"""Build small git repositories in a temporary folder, for tests that read commits."""

import shutil
import subprocess
from pathlib import Path

import pytest

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def git(root: Path, *arguments: str) -> str:
    """Run git in ``root`` with a fixed identity, returning its output."""
    return subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.org",
            *arguments,
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def write(root: Path, files: dict[str, str]) -> None:
    """Write ``{relative path: contents}`` under ``root``."""
    for rel_path, text in files.items():
        path = root / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def a_commit(root: Path, files: dict[str, str]) -> str:
    """Commit ``files`` into a new repository at ``root``; return the commit id."""
    root.mkdir(parents=True, exist_ok=True)
    git(root, "init", "--initial-branch", "main")
    write(root, files)
    git(root, "add", "--all")
    git(root, "commit", "--message", "files")
    return git(root, "rev-parse", "HEAD").strip()
