"""Read a repository as one commit holds it, never as its folder happens to look.

A clone's folder can hold files the commit does not: edits, untracked notes,
build output. Everything here goes through git's own objects at a full commit id
instead, so the text that is indexed, and later served, is exactly the commit's.

Only ordinary files are read. Links (which can point outside the repository) and
submodules are left out. No repository code runs: no hooks, filters or textconv,
and no replacement objects or lazy fetches. Every git call has a deadline and
its exit status checked. A source may also carry a
:class:`~juena_rag.deadline.Deadline` for the whole piece of work it serves, which
then cuts each git call short.
"""

import os
import re
import subprocess
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from juena_rag.deadline import Deadline, OutOfTime

#: The largest file :meth:`IndexedSource.read` returns unless told otherwise.
DEFAULT_MAX_BYTES = 512 * 1024

# Git's modes for an ordinary file and an executable one.
_FILE_MODES = (b"100644", b"100755")
# A full SHA-1 or SHA-256 object id. Anything shorter or symbolic could move.
_COMMIT = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")
# Per git call. Listing a large repository's tree takes well under a second.
_TIMEOUT_SECONDS = 30
# How much one batch read may return, so each call stays well within the deadline.
_BATCH_BYTES = 16 * 1024 * 1024
# Paths per `git grep` call, and their bytes on its command line: far below any
# system's argument limit.
_GREP_PATHS = 1000
_GREP_PATH_BYTES = 64 * 1024


@dataclass(frozen=True)
class Entry:
    """One ordinary file in a commit, and the commit it was listed from."""

    path: str
    object_id: str
    size: int
    revision: str


def decode(data: bytes) -> str:
    """Text from a file's bytes, the same way for indexing and for reading.

    Invalid UTF-8 costs only the bad characters. Line endings become ``\\n``,
    as Python's text mode does when reading from disk.
    """
    text = data.decode("utf-8", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")


class GitError(RuntimeError):
    """The clone cannot produce what was asked: git failed or stalled, or an
    object is missing.

    A RuntimeError, so callers that catch RuntimeError keep working. The
    message names the clone's directory: never pass it on to a caller outside.
    """


@dataclass(frozen=True)
class IndexedSource:
    """A local clone, read at one commit.

    Args:
        root: The clone's root directory.
        revision: The full id of a commit in it.
        deadline: When the work this source serves must stop, if ever. Each git
            call then gets at most the time left.

    Raises:
        ValueError: If ``revision`` is not a commit's own full id: a tree or a
            tag, a branch whose name looks like an id, or a shortened id of a
            longer hash.
        GitError: If git cannot find it.
        OutOfTime: If ``deadline`` passes; from any method that runs git, too.
    """

    root: Path
    revision: str
    deadline: Deadline | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if not _COMMIT.fullmatch(self.revision):
            raise ValueError(f"Expected a full Git commit id, not {self.revision!r}")
        # Git resolves what it is given -- possibly a branch, or a short id --
        # and reports the object it found. Only the commit's own id is accepted,
        # so the source can never move to another commit.
        found = self._git(
            "cat-file",
            "--batch-check=%(objectname) %(objecttype)",
            input=f"{self.revision}\n".encode("ascii"),
        ).split()
        if found[-1:] == [b"missing"]:
            raise GitError(f"{self.revision} is not in {self.root}")
        if found != [self.revision.encode("ascii"), b"commit"]:
            raise ValueError(f"{self.revision} is not the full id of a commit")

    def files(self) -> list[Entry]:
        """Every ordinary file in the commit, sorted by path.

        A path that is not valid UTF-8 is left out: it could not be stored as a
        chunk's ``source_uri`` or asked for again.

        Raises:
            GitError: If any file's object is missing from the clone, even
                one a caller would go on to skip. A clone missing objects of its
                own commit is damaged, and should be noticed rather than indexed.
        """
        output = self._git("ls-tree", "-r", "-l", "-z", "--full-tree", self.revision)
        entries = [self._parse(record) for record in output.split(b"\0") if record]
        return sorted(
            (entry for entry in entries if entry is not None), key=lambda e: e.path
        )

    def entry(self, path: str) -> Entry | None:
        """The ordinary file at ``path`` in the commit, or None.

        None also for a directory, a link, a submodule, or a path that tries to
        leave the repository.
        """
        file = PurePosixPath(path)
        if (
            not file.name
            or file.is_absolute()
            or ".." in file.parts
            or "\0" in path
            or str(file) != path
        ):
            return None
        output = self._git("ls-tree", "-l", "-z", self.revision, "--", path)
        found = [self._parse(record) for record in output.split(b"\0") if record]
        return next((e for e in found if e is not None and e.path == path), None)

    def read(self, path: str, max_bytes: int = DEFAULT_MAX_BYTES) -> str | None:
        """The text of one ordinary file of at most ``max_bytes``, or None."""
        found = self.entry(path)
        if found is None or found.size > max_bytes:
            return None
        return decode(self._git("cat-file", "blob", found.object_id))

    def grep(self, text: str, entries: Sequence[Entry]) -> list[Entry]:
        """The entries whose bytes hold ``text``, in the order given.

        Literal and case-sensitive, at the commit, never the folder. Only the
        given entries are searched, a group of paths per ``git grep`` call, so
        git never reads a file the caller has ruled out. Binary files are not
        skipped: whether a file counts as binary is left to the caller, since
        git would decide that from attributes outside the commit.

        Raises:
            ValueError: If an entry was listed from another commit.
            GitError: If git fails or stalls, or cannot read one of the files.
        """
        by_path: dict[str, Entry] = {}
        for entry in entries:
            if entry.revision != self.revision:
                raise ValueError(
                    f"{entry.path!r} was listed at {entry.revision}, "
                    f"not {self.revision}"
                )
            by_path[entry.path] = entry
        found: set[str] = set()
        group: list[str] = []
        size = 0
        for path in by_path:
            length = len(path.encode("utf-8")) + 1
            if group and (
                len(group) >= _GREP_PATHS or size + length > _GREP_PATH_BYTES
            ):
                found.update(self._grep_group(text, group))
                group, size = [], 0
            group.append(path)
            size += length
        if group:
            found.update(self._grep_group(text, group))
        return [entry for path, entry in by_path.items() if path in found]

    def _grep_group(self, text: str, paths: list[str]) -> list[str]:
        """The paths of ``paths`` whose files hold ``text``: one git call."""
        output = self._git(
            "grep",
            "--fixed-strings",
            "--files-with-matches",
            # Search every file as text, so git never consults attributes to
            # decide what is binary: a bad line there would warn on stderr.
            "--text",
            "-z",
            "--no-color",
            "--no-textconv",
            "-e",
            text,
            self.revision,
            "--",
            *paths,
            # git grep answers 1 when nothing matches, and 0 when it could not
            # read a file it skipped: only its stderr tells.
            allowed=(0, 1),
            quiet=True,
        )
        prefix = f"{self.revision}:".encode("ascii")
        return [
            record.removeprefix(prefix).decode("utf-8", errors="replace")
            for record in output.split(b"\0")
            if record.startswith(prefix)
        ]

    def read_many(
        self, entries: Iterable[Entry], *, batch_bytes: int | None = None
    ) -> Iterator[tuple[Entry, str]]:
        """The text of each entry, in order.

        Read in groups of up to ``batch_bytes`` (16 MiB by default), each one
        ``git cat-file --batch`` call that finishes, within the deadline, before
        its files are handed over. So the time a caller spends between files
        never counts against git, and a caller that stops early has read at most
        one group more than it used.

        Raises:
            ValueError: If an entry was listed from another commit.
            GitError: If git fails, stalls, or cannot produce an entry's file.
        """
        limit = batch_bytes or _BATCH_BYTES
        group: list[Entry] = []
        size = 0
        for entry in entries:
            if entry.revision != self.revision:
                raise ValueError(
                    f"{entry.path!r} was listed at {entry.revision}, "
                    f"not {self.revision}"
                )
            if group and size + entry.size > limit:
                yield from self._read_group(group)
                group, size = [], 0
            group.append(entry)
            size += entry.size
        if group:
            yield from self._read_group(group)

    def _read_group(self, group: list[Entry]) -> Iterator[tuple[Entry, str]]:
        """Read one group with a single ``cat-file --batch`` call."""
        request = "".join(f"{entry.object_id}\n" for entry in group)
        output = self._git("cat-file", "--batch", input=request.encode("ascii"))
        position = 0
        for entry in group:
            end = output.find(b"\n", position)
            header = output[position:end].split() if end >= 0 else []
            if len(header) != 3 or header[1] != b"blob":
                raise GitError(f"Git could not read {entry.path!r} at {self.revision}")
            start = end + 1
            stop = start + int(header[2])
            if output[stop : stop + 1] != b"\n":
                raise GitError(f"Incomplete Git output for {entry.path!r}")
            yield entry, decode(output[start:stop])
            position = stop + 1

    def _parse(self, record: bytes) -> Entry | None:
        """An ``ls-tree -l -z`` record as an Entry, if it is an ordinary file."""
        info, _, raw_path = record.partition(b"\t")
        mode, kind, object_id, size = info.split()
        if mode not in _FILE_MODES or kind != b"blob":
            return None
        try:
            path = raw_path.decode("utf-8")
        except UnicodeDecodeError:
            return None
        if not size.isdigit():
            # `ls-tree -l` prints a size it cannot find, such as `BAD`, when the
            # object is missing from the clone.
            raise GitError(
                f"{path!r} at {self.revision} has no object in {self.root}; "
                "the clone is incomplete"
            )
        return Entry(
            path=path,
            object_id=object_id.decode("ascii"),
            size=int(size),
            revision=self.revision,
        )

    def _git(
        self,
        *arguments: str,
        input: bytes | None = None,
        allowed: tuple[int, ...] = (0,),
        quiet: bool = False,
    ) -> bytes:
        """Run one git command within the deadline.

        Args:
            allowed: Exit statuses that are answers, not failures.
            quiet: Take anything git writes to stderr as a failure, whatever
                its exit status.

        Raises:
            GitError: If git fails or stalls; a stalled git is killed.
            OutOfTime: If the source's deadline has passed, or passes while
                git runs; git is then killed too.
        """
        timeout = _TIMEOUT_SECONDS
        if self.deadline is not None:
            timeout = min(timeout, self.deadline.left())
        command = [
            "git",
            "--no-replace-objects",
            "--literal-pathspecs",
            "-C",
            str(self.root),
            *arguments,
        ]
        try:
            result = subprocess.run(
                command,
                input=input,
                capture_output=True,
                timeout=timeout,
                # A partial clone would otherwise fetch a missing object.
                env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
                check=False,
            )
        except OSError as error:
            # No git on the PATH, or it could not be started.
            raise GitError(f"`git` could not run: {error}") from None
        except subprocess.TimeoutExpired:
            if timeout < _TIMEOUT_SECONDS:
                # The deadline set the limit: the work ran out of time, and
                # nothing says the clone is broken.
                raise OutOfTime(
                    f"`git {arguments[0]}` was stopped at the deadline"
                ) from None
            raise GitError(
                f"`git {' '.join(arguments)}` in {self.root} took longer than "
                f"{_TIMEOUT_SECONDS}s and was stopped"
            ) from None
        if result.returncode not in allowed or (quiet and result.stderr):
            message = result.stderr.decode(errors="replace").strip()
            raise GitError(
                f"`git {' '.join(arguments)}` failed in {self.root} with exit "
                f"{result.returncode}: {message}"
            )
        return result.stdout
