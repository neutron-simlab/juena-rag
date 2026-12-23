"""Reading a repository at a commit -- `juena_rag.repos`.

Every test builds a small git repository in a temporary folder.
"""

import os
import shutil
import subprocess
import time

import pytest
from gitrepo import a_commit, git, needs_git, write

from juena_rag.deadline import Deadline, OutOfTime
from juena_rag.repos import GitError, IndexedSource, decode
from juena_rag.repos import source as source_module

pytestmark = needs_git


def test_only_a_full_commit_id_is_accepted(tmp_path):
    for revision in ["HEAD", "main", "abc123", "A" * 40]:
        with pytest.raises(ValueError, match="full Git commit"):
            IndexedSource(tmp_path, revision)


def test_files_lists_the_commit_not_the_folder(tmp_path):
    revision = a_commit(tmp_path, {"b.py": "b = 1", "a/c.py": "c = 1"})
    write(tmp_path, {"b.py": "edited = 1", "untracked.py": "u = 1"})
    (tmp_path / ".gitignore").write_text("ignored.py\n")
    write(tmp_path, {"ignored.py": "i = 1"})

    source = IndexedSource(tmp_path, revision)

    assert [entry.path for entry in source.files()] == ["a/c.py", "b.py"]
    assert source.read("b.py") == "b = 1"
    assert source.read("untracked.py") is None


def test_links_are_not_files(tmp_path):
    a_commit(tmp_path, {"real.py": "x = 1"})
    os.symlink("real.py", tmp_path / "link.py")
    os.symlink("/etc/hosts", tmp_path / "outside.py")
    git(tmp_path, "add", "link.py", "outside.py")
    git(tmp_path, "commit", "--message", "links")
    revision = git(tmp_path, "rev-parse", "HEAD").strip()

    source = IndexedSource(tmp_path, revision)

    assert [entry.path for entry in source.files()] == ["real.py"]
    assert source.read("link.py") is None
    assert source.read("outside.py") is None


@pytest.mark.parametrize(
    "path", ["../escaped.py", "/etc/hosts", "a/../b.py", "a/./c.py", "a", "", "a\0.py"]
)
def test_paths_that_leave_or_bend_are_refused(tmp_path, path):
    revision = a_commit(tmp_path, {"a/c.py": "c = 1", "b.py": "b = 1"})

    assert IndexedSource(tmp_path, revision).read(path) is None


def test_an_oversized_file_is_not_read(tmp_path):
    revision = a_commit(tmp_path, {"big.py": "x" * 2000, "small.py": "x = 1"})
    source = IndexedSource(tmp_path, revision)

    assert source.read("big.py", max_bytes=1000) is None
    assert source.read("small.py", max_bytes=1000) == "x = 1"


def test_a_later_commit_does_not_change_an_earlier_read(tmp_path):
    first = a_commit(tmp_path, {"a.py": "old = 1"})
    write(tmp_path, {"a.py": "new = 1", "b.py": "b = 1"})
    git(tmp_path, "add", "--all")
    git(tmp_path, "commit", "--message", "later")

    source = IndexedSource(tmp_path, first)

    assert source.read("a.py") == "old = 1"
    assert [entry.path for entry in source.files()] == ["a.py"]


def test_a_missing_commit_raises(tmp_path):
    a_commit(tmp_path, {"a.py": "a = 1"})

    with pytest.raises(RuntimeError, match="is not in"):
        IndexedSource(tmp_path, "0" * 40)


def test_a_tree_or_a_tag_is_not_accepted_as_a_commit(tmp_path):
    """Both are full ids that `ls-tree` would read; only a commit is a revision."""
    a_commit(tmp_path, {"a.py": "a = 1"})
    git(tmp_path, "tag", "--annotate", "v1", "--message", "tag")
    tree = git(tmp_path, "rev-parse", "HEAD^{tree}").strip()
    tag = git(tmp_path, "rev-parse", "v1").strip()

    for object_id in [tree, tag]:
        with pytest.raises(ValueError, match="not the full id of a commit"):
            IndexedSource(tmp_path, object_id)


def test_a_branch_named_like_a_commit_id_is_not_accepted(tmp_path):
    """A branch can move; a source read through one could change under its reader."""
    a_commit(tmp_path, {"a.py": "a = 1"})
    branch = "ab" * 32
    git(tmp_path, "branch", branch)

    with pytest.raises(ValueError, match="not the full id of a commit"):
        IndexedSource(tmp_path, branch)


def test_a_shortened_id_of_a_longer_hash_is_not_accepted(tmp_path):
    """In a SHA-256 repository, 40 hex characters are only a prefix."""
    try:
        git(tmp_path, "init", "--object-format=sha256", "--initial-branch", "main")
    except subprocess.CalledProcessError:
        pytest.skip("this git cannot create SHA-256 repositories")
    write(tmp_path, {"a.py": "a = 1"})
    git(tmp_path, "add", "--all")
    git(tmp_path, "commit", "--message", "files")
    full = git(tmp_path, "rev-parse", "HEAD").strip()
    assert len(full) == 64

    assert IndexedSource(tmp_path, full).read("a.py") == "a = 1"
    with pytest.raises(ValueError, match="not the full id of a commit"):
        IndexedSource(tmp_path, full[:40])


def test_entries_from_another_commit_are_refused(tmp_path):
    """A reader must never return another commit's version of a file."""
    first_id = a_commit(tmp_path, {"a.py": "version = 1"})
    write(tmp_path, {"a.py": "version = 2"})
    git(tmp_path, "commit", "--all", "--message", "two")
    second_id = git(tmp_path, "rev-parse", "HEAD").strip()
    first = IndexedSource(tmp_path, first_id)
    second = IndexedSource(tmp_path, second_id)

    assert second.read("a.py") == "version = 2"
    listed_first = first.entry("a.py")
    assert listed_first is not None
    with pytest.raises(ValueError, match="was listed at"):
        list(second.read_many([listed_first]))


def test_a_missing_object_names_the_file_and_the_commit(tmp_path):
    """Even for a file ingestion would skip: a damaged clone stops the ingest."""
    revision = a_commit(tmp_path, {"kept.py": "k = 1", "excluded.csv": "1,2"})
    object_id = git(tmp_path, "rev-parse", f"{revision}:excluded.csv").strip()
    (tmp_path / ".git" / "objects" / object_id[:2] / object_id[2:]).unlink()

    with pytest.raises(RuntimeError, match="'excluded.csv' at .* clone is incomplete"):
        IndexedSource(tmp_path, revision).files()


def test_read_many_keeps_order_across_several_groups(tmp_path, monkeypatch):
    """Out of path order, with a repeated entry and an empty file, in tiny groups."""
    monkeypatch.setattr(source_module, "_BATCH_BYTES", 10)
    files = {f"f{index}.py": f"value = {index}" for index in range(5)} | {"e.py": ""}
    revision = a_commit(tmp_path, files)
    source = IndexedSource(tmp_path, revision)
    by_path = {entry.path: entry for entry in source.files()}
    wanted = ["f4.py", "e.py", "f0.py", "f2.py", "f0.py", "f3.py"]

    read = [(e.path, text) for e, text in source.read_many(by_path[p] for p in wanted)]

    assert read == [(path, files[path]) for path in wanted]


@pytest.fixture
def broken_batch_git(tmp_path, monkeypatch):
    """Put a `git` on PATH that misbehaves only for `cat-file --batch`.

    Returns a function that takes the shell line to run in place of the batch read.
    """
    real = shutil.which("git")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()

    def install(batch: str) -> None:
        script = bin_dir / "git"
        script.write_text(
            "#!/bin/sh\n"
            f'case " $* " in *" --batch "*) {batch} ;; *) exec "{real}" "$@" ;; esac\n'
        )
        script.chmod(0o755)
        monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")

    return install


def test_a_stalled_batch_read_is_stopped(tmp_path, monkeypatch, broken_batch_git):
    revision = a_commit(tmp_path / "repo", {"a.py": "a = 1"})
    source = IndexedSource(tmp_path / "repo", revision)
    monkeypatch.setattr(source_module, "_TIMEOUT_SECONDS", 0.5)
    broken_batch_git("exec sleep 5")

    with pytest.raises(RuntimeError, match="longer than"):
        list(source.read_many(source.files()))


def test_a_failed_batch_read_is_not_taken_as_success(tmp_path, broken_batch_git):
    """Valid output followed by a failing exit status must still fail."""
    revision = a_commit(tmp_path / "repo", {"a.py": "a = 1"})
    source = IndexedSource(tmp_path / "repo", revision)
    broken_batch_git(f'"{shutil.which("git")}" "$@"; exit 7')

    with pytest.raises(RuntimeError, match="exit 7"):
        list(source.read_many(source.files()))


def test_read_many_returns_every_file_in_order(tmp_path):
    revision = a_commit(tmp_path, {"a.py": "a = 1", "b.py": "b = 2", "c.py": ""})
    source = IndexedSource(tmp_path, revision)

    read = [(entry.path, text) for entry, text in source.read_many(source.files())]

    assert read == [("a.py", "a = 1"), ("b.py", "b = 2"), ("c.py", "")]


def test_decoding_matches_reading_text_from_disk(tmp_path):
    """Indexed text must not change because it now comes from git."""
    raw = b"caf\xc3\xa9\r\nline\rend\n\xff\n"
    (tmp_path / "f.txt").write_bytes(raw)

    assert decode(raw) == (tmp_path / "f.txt").read_text(
        encoding="utf-8", errors="replace"
    )


def test_grep_is_literal_and_reads_the_commit(tmp_path):
    revision = a_commit(
        tmp_path,
        {
            "a.py": "pattern = r'a.b*'\n",
            "b.py": "axbbb = 1\n",
            "dir: with colon/c.py": "-e = 'a.b*'\n",
        },
    )
    write(tmp_path, {"a.py": "edited\n", "untracked.py": "a.b*\n"})

    source = IndexedSource(tmp_path, revision)

    def grep(text):
        return [entry.path for entry in source.grep(text, source.files())]

    # Regular-expression characters, and a leading dash, match only themselves.
    assert grep("a.b*") == ["a.py", "dir: with colon/c.py"]
    assert grep("-e =") == ["dir: with colon/c.py"]
    assert grep("nothing like this") == []
    assert grep("edited") == []


def test_grep_searches_only_the_entries_given(tmp_path, monkeypatch):
    files = {f"f{i}.py": "same = 1\n" for i in range(7)}
    revision = a_commit(tmp_path, files | {"skip.py": "same = 1\n"})
    source = IndexedSource(tmp_path, revision)
    given = [entry for entry in source.files() if entry.path != "skip.py"]
    # Given in reverse: the answer keeps the order given.
    given.reverse()

    whole = source.grep("same", given)
    monkeypatch.setattr(source_module, "_GREP_PATHS", 2)
    grouped = source.grep("same", given)

    assert whole == grouped == given
    assert source.grep("same", []) == []


def test_grep_refuses_entries_from_another_commit(tmp_path):
    first = a_commit(tmp_path, {"a.py": "a = 1\n"})
    write(tmp_path, {"a.py": "a = 2\n"})
    git(tmp_path, "commit", "--all", "--message", "two")
    second = IndexedSource(tmp_path, git(tmp_path, "rev-parse", "HEAD").strip())

    with pytest.raises(ValueError, match="was listed at"):
        second.grep("a", IndexedSource(tmp_path, first).files())


def test_read_many_in_small_batches_keeps_order(tmp_path):
    files = {f"f{i}.py": f"value = {i}\n" * (i + 1) for i in range(5)}
    revision = a_commit(tmp_path, files)
    source = IndexedSource(tmp_path, revision)

    read = [
        (e.path, text) for e, text in source.read_many(source.files(), batch_bytes=1)
    ]

    assert read == sorted(files.items())


def test_grep_over_a_missing_object_raises(tmp_path):
    revision = a_commit(tmp_path, {"a.py": "a = 1\n", "b.py": "b = 1\n"})
    source = IndexedSource(tmp_path, revision)
    # Listed while the clone was whole; then b.py's object goes missing.
    entries = source.files()
    missing = entries[1].object_id
    (tmp_path / ".git" / "objects" / missing[:2] / missing[2:]).unlink()

    with pytest.raises(source_module.GitError):
        source.grep("= 1", entries)


# --------------------------------------------------------------------------- #
# A deadline for the whole piece of work
# --------------------------------------------------------------------------- #


def test_a_git_call_running_into_the_deadline_is_stopped_as_out_of_time(
    tmp_path, broken_batch_git
):
    revision = a_commit(tmp_path / "repo", {"a.py": "a = 1"})
    source = IndexedSource(tmp_path / "repo", revision, Deadline(0.5))
    broken_batch_git("exec sleep 5")

    started = time.monotonic()
    with pytest.raises(OutOfTime):
        list(source.read_many(source.files()))

    # Stopped at the deadline, not at git's own 30 s.
    assert time.monotonic() - started < 3
    assert not issubclass(OutOfTime, GitError)


def test_no_git_starts_once_the_deadline_has_passed(tmp_path, monkeypatch):
    revision = a_commit(tmp_path / "repo", {"a.py": "a = 1"})
    deadline = Deadline(60)
    source = IndexedSource(tmp_path / "repo", revision, deadline)
    log = tmp_path / "git-calls"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "git"
    script.write_text(
        f'#!/bin/sh\necho "$*" >> "{log}"\nexec "{shutil.which("git")}" "$@"\n'
    )
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")

    deadline.end = time.monotonic() - 1
    with pytest.raises(OutOfTime):
        source.files()
    with pytest.raises(OutOfTime):
        IndexedSource(tmp_path / "repo", revision, deadline)

    assert not log.exists()


def test_a_stall_well_before_the_deadline_is_still_a_git_error(
    tmp_path, monkeypatch, broken_batch_git
):
    """Git's own limit, not the deadline, stopped it: the clone is at fault."""
    revision = a_commit(tmp_path / "repo", {"a.py": "a = 1"})
    source = IndexedSource(tmp_path / "repo", revision, Deadline(60))
    monkeypatch.setattr(source_module, "_TIMEOUT_SECONDS", 0.5)
    broken_batch_git("exec sleep 5")

    with pytest.raises(GitError, match="longer than"):
        list(source.read_many(source.files()))


def test_a_deadline_does_not_change_what_is_read(tmp_path):
    revision = a_commit(tmp_path, {"a.py": "a = 1\n"})

    assert IndexedSource(tmp_path, revision, Deadline(60)) == IndexedSource(
        tmp_path, revision
    )
    assert IndexedSource(tmp_path, revision, Deadline(60)).read("a.py") == "a = 1\n"
