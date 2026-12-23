"""What codes-mcp answers: find a repository, gather checked evidence, search
its text, read a file.

Moved from juena-chatbot's research and search tools, without the chatbot's
model selector: over MCP the calling agent is the model, so every checked
candidate goes back to it.

Search hits and definitions rows only say where to look. Every excerpt returned
is read from git at the repository's active commit, and a search hit counts
only if the file there holds exactly the indexed text at the indexed offsets.
Text that is in the index but not in the commit is never returned.

Each function answers with a JSON-ready dict. ``status`` tells apart the cases a
caller acts on differently:

- ``ok`` / ``empty``: an answer, with or without evidence.
- ``unknown_repo``: no such code repository. Also the answer for a source that
  is not code, so the two cannot be told apart.
- ``missing_commit``: the clone cannot produce the indexed commit, or a file in
  it. The answer never names the clone's directory.
- ``retry``: the index moved to another commit during the call.

A call given a :class:`~juena_rag.deadline.Deadline` raises
:class:`~juena_rag.deadline.OutOfTime` when it passes during git work, rather than
answer with a status. The store's own waits are its business: codes-mcp passes one
bound to the same deadline, from :meth:`~juena_rag.store.code.CodeStore.within`.

``truncated`` means the same thing at two levels:

- On an answer: evidence was left out -- a count cap, the file cap, the
  definitions row limit, or more checked excerpts than were returned.
- On an evidence record: its ``excerpt`` shows less than its
  ``start_line``..``end_line``; ``read-file`` shows the rest.
"""

import re
import unicodedata
from fnmatch import fnmatchcase
from itertools import islice
from pathlib import Path, PurePosixPath

from juena_rag.deadline import Deadline
from juena_rag.repos.calls import Targets, call_candidates
from juena_rag.repos.declarations import (
    IDENTIFIER,
    LANGUAGES,
    citation_path,
    confirmed_definition,
    definition_candidates,
    lookup_names,
)
from juena_rag.repos.source import DEFAULT_MAX_BYTES, Entry, GitError, IndexedSource
from juena_rag.schema.models import SearchHit
from juena_rag.store.base import ReadableStore

INTENTS = ("auto", "definition", "calls", "documentation")

MAX_QUERY_CHARS = 2000
MAX_SYMBOL_CHARS = 512

#: Excerpts in one answer. The search's SEARCH_HITS cover the chatbot's
#: fivefold over-fetch, so enough documentation survives its filter.
EXCERPTS = 5

#: One search per request serves both file choice and excerpts: this many hits,
#: of which at most MEANING_HITS code blocks choose the files read for
#: declarations and calls, and at most MAX_FILES files are then read.
SEARCH_HITS = 50
MEANING_HITS = 20
MAX_FILES = 5

#: Most definitions rows one lookup reads, the most the store allows.
DEFINITION_ROWS = 100

#: Characters of one excerpt. A chunk is about 3,000.
MAX_EXCERPT_CHARS = 6000

#: ``read-file``: most lines per call, and characters per line.
MAX_LINES = 500
MAX_LINE_CHARS = 2000

MAX_REPOSITORIES = 50

#: ``search-text``: the longest text and glob, matches per answer and per file,
#: and characters shown of one matching line.
MAX_TEXT_CHARS = 200
MAX_GLOB_CHARS = 200
MAX_MATCHES = 50
MAX_MATCHES_PER_FILE = 5
MAX_MATCH_CHARS = 500

#: The longest ``/repos/<repo_id>/<path>`` read-file takes, so the longest any
#: tool shows: search-text leaves out a file whose path is longer, and
#: query-repo a record with such a ``path`` or ``caller_path``.
MAX_PATH_CHARS = 1024

#: search-text reads candidate files in groups of this many bytes, so a search
#: that has its matches early stops having read little more.
SEARCH_READ_BYTES = 1024 * 1024


class BadArgument(ValueError):
    """A malformed argument. Its message is written for the caller to read.

    Only this, of all ``ValueError``s, says something safe to pass on: one from
    the embedder, the database or a parser may carry internal details.
    """


class _Moved(Exception):
    """The index moved to another commit during the call."""


# --------------------------------------------------------------------------- #
# resolve-repo-id
# --------------------------------------------------------------------------- #


def _label(value: str) -> str:
    return "".join(ch for ch in value.casefold() if ch.isalnum())


def resolve_repo_id(
    store: ReadableStore,
    query: str = "",
    name: str = "",
    descriptions: dict[str, str] | None = None,
) -> dict:
    """List the code repositories, the best matches for ``name`` and ``query`` first.

    Every repository is listed, so a caller sees related projects too: exact
    id or title matches for ``name`` come first, then those sharing the most
    words with ``query``.

    Args:
        store: The reader to list sources from.
        query: What the caller is looking for, in words.
        name: A repository's name or id, as the caller knows it.
        descriptions: A description per repository id, from the deployment's
            repository configuration. Never adds a repository.

    Returns:
        ``{"repositories": [{"repo_id", "title", "description"}], "truncated"}``.
    """
    descriptions = descriptions or {}
    wanted = _label(name)
    terms = set(re.findall(r"[a-z0-9]{3,}", query.casefold()))
    repositories = [
        {
            "repo_id": row.source_id,
            "title": row.title or row.source_id,
            "description": descriptions.get(row.source_id, ""),
        }
        for row in store.list_sources()
    ]

    def rank(repository: dict) -> tuple[bool, int, str]:
        exact = bool(wanted) and wanted in {
            _label(repository["repo_id"]),
            _label(repository["title"]),
        }
        text = " ".join(repository.values()).casefold()
        return not exact, -sum(term in text for term in terms), repository["repo_id"]

    repositories.sort(key=rank)
    return {
        "repositories": repositories[:MAX_REPOSITORIES],
        "truncated": len(repositories) > MAX_REPOSITORIES,
    }


# --------------------------------------------------------------------------- #
# Opening a repository at its active commit
# --------------------------------------------------------------------------- #


def _open(
    store: ReadableStore,
    clones: Path,
    repo_id: str,
    expected_revision: str | None = None,
    deadline: Deadline | None = None,
) -> tuple[str, str | None, IndexedSource | None]:
    """Resolve the scope before any embedding or git work.

    Args:
        expected_revision: If given and the index has moved from it, answer
            ``retry`` before the clone is opened: the clone may not hold the
            new commit yet, and the caller's evidence is stale either way.
        deadline: Given to the clone, so every git call stops by it.

    Returns:
        A status, the active revision, and the clone at it when the status is
        ``ok``.
    """
    row = store.get_structure(repo_id)
    if row is None or row.active_revision is None:
        return "unknown_repo", None, None
    revision = row.active_revision
    if expected_revision is not None and expected_revision != revision:
        return "retry", revision, None
    # An id is one directory name under the clones, never a path.
    if repo_id in {"", ".", ".."} or Path(repo_id).name != repo_id:
        return "missing_commit", revision, None
    try:
        source = IndexedSource(clones / repo_id, revision, deadline)
    except (ValueError, GitError):
        return "missing_commit", revision, None
    return "ok", revision, source


# --------------------------------------------------------------------------- #
# query-repo
# --------------------------------------------------------------------------- #


def query_repo(
    store: ReadableStore,
    clones: Path,
    repo_id: str,
    query: str,
    symbol: str = "",
    intent: str = "auto",
    deadline: Deadline | None = None,
) -> dict:
    """Gather checked evidence from one repository at its active commit.

    Args:
        store: The reader; codes-mcp passes a code-only one.
        clones: The directory holding one clone per repository id.
        repo_id: The repository to search.
        query: The question.
        symbol: An exact name, e.g. ``Job.step``, or empty. For ``calls``, the
            calling function.
        intent: ``auto``, ``definition``, ``calls`` or ``documentation``.
        deadline: When git must stop. None means its own limit per command.

    Returns:
        ``{"repo_id", "revision", "status", "truncated", "evidence"}``.

    Raises:
        BadArgument: If an argument is malformed.
        OutOfTime: If ``deadline`` passes.
    """
    if intent not in INTENTS:
        raise BadArgument(f"intent must be one of {', '.join(INTENTS)}")
    query = query.strip()
    if not query or len(query) > MAX_QUERY_CHARS:
        raise BadArgument(f"query must be 1 to {MAX_QUERY_CHARS} characters")
    symbol = symbol.strip()
    # Older prompts put the name alone in the question, e.g. "Job.step".
    if not symbol and IDENTIFIER.fullmatch(query):
        symbol = query
    if symbol and (len(symbol) > MAX_SYMBOL_CHARS or not IDENTIFIER.fullmatch(symbol)):
        raise BadArgument("symbol must be one name such as Job.step, or empty")

    status, revision, source = _open(store, clones, repo_id, deadline=deadline)
    answer = {
        "repo_id": repo_id,
        "revision": revision,
        "status": status,
        "truncated": False,
        "evidence": [],
    }
    if source is None:
        return answer

    request = _Request(store, source, repo_id, query)
    try:
        evidence, truncated = _gather(request, symbol, intent)
    except _Moved:
        return answer | {"status": "retry"}
    except GitError:
        # A file's object is missing, or git failed: what git said names the
        # clone's directory, so it stays out of the answer. Anything else, such
        # as the embedding service failing, is not the clone's fault and is
        # left to the caller.
        return answer | {"status": "missing_commit"}
    # The index may have moved after the last row was read.
    if store.get_structure(repo_id, revision=revision) is None:
        return answer | {"status": "retry"}
    # A citation read-file would refuse is no evidence: leave it out, as
    # search-text leaves out such files.
    evidence = [
        record
        for record in evidence
        if all(
            len(record.get(key) or "") <= MAX_PATH_CHARS
            for key in ("path", "caller_path")
        )
    ]
    return answer | {
        "status": "ok" if evidence else "empty",
        "truncated": truncated,
        "evidence": evidence,
    }


class _Request:
    """One query against one repository. The question is embedded at most once."""

    def __init__(
        self, store: ReadableStore, source: IndexedSource, repo_id: str, query: str
    ) -> None:
        self.store = store
        self.source = source
        self.repo_id = repo_id
        self.query = query
        self._hits: list[SearchHit] | None = None
        # Imports followed for `calls`, shared by the exact and the search pass.
        self.targets = Targets()

    def hits(self) -> list[SearchHit]:
        """The closest chunks at the pinned commit, searched on first use."""
        if self._hits is None:
            result = self.store.search(
                self.query,
                sources=[self.repo_id],
                categories=["code"],
                k=max(SEARCH_HITS * 4, 100),
                n=SEARCH_HITS,
            )
            if any(hit.source_revision != self.source.revision for hit in result.hits):
                raise _Moved
            self._hits = result.hits
        return self._hits


def _gather(request: _Request, symbol: str, intent: str) -> tuple[list[dict], bool]:
    if intent == "documentation":
        return _excerpts(request, documentation=True)

    store, source, repo_id, query = (
        request.store,
        request.source,
        request.repo_id,
        request.query,
    )
    calls = intent == "calls"
    languages = {"python"} if calls else LANGUAGES

    # 1. Declarations by name, at the commit this clone holds.
    names = lookup_names(query, symbol)
    hits = (
        store.definitions(names, sources=[repo_id], limit=DEFINITION_ROWS)
        if names
        else []
    )
    if any(hit.revision != source.revision for hit in hits):
        raise _Moved
    # Rows past the limit were never seen, so the files below may miss one.
    rows_cut = len(hits) == DEFINITION_ROWS
    # A question that names nothing the repository declares is about meaning.
    if intent == "auto" and not symbol and not hits:
        return _excerpts(request, documentation=False)
    named = list(
        dict.fromkeys(
            (PurePosixPath(hit.source_uri), hit.language)
            for hit in hits
            if hit.language in languages
        )
    )

    # 2. A unique, exact row confirmed by the file needs no search. The whole
    # lookup is checked first: one row seen after dropping others proves nothing.
    if symbol and len(hits) == 1 and named:
        hit = hits[0]
        if calls:
            found, cut = call_candidates(
                source, repo_id, named, query, symbol, request.targets
            )
            if (
                found
                and hit.dotted == symbol
                and hit.start_line == found[0]["caller_line"]
            ):
                return found, cut
        else:
            found, cut = definition_candidates(source, repo_id, named, query, symbol)
            if len(found) == 1 and confirmed_definition(
                repo_id, source.revision, hit, found[0]
            ):
                return found, cut

    # 3. A description, a miss or an ambiguous name needs the search as well.
    related = _code_files(request, languages)
    files, files_cut = _files_to_read(named, related, query)
    if calls:
        found, cut = call_candidates(
            source, repo_id, files, query, symbol, request.targets
        )
    else:
        found, cut = definition_candidates(source, repo_id, files, query, symbol)
    if intent == "auto" and not found:
        excerpts, excerpts_cut = _excerpts(request, documentation=False)
        # Files or rows left unread may have held the declaration.
        return excerpts, excerpts_cut or files_cut or rows_cut
    return found, cut or files_cut or rows_cut


def _code_files(
    request: _Request, languages: set[str]
) -> list[tuple[PurePosixPath, str]]:
    """The files of the closest code blocks, in rank order, that can be parsed."""
    blocks = [hit for hit in request.hits() if hit.chunk_kind == "code_block"]
    files = []
    for hit in blocks[:MEANING_HITS]:
        if not hit.source_uri:
            continue
        path = PurePosixPath(hit.source_uri)
        language = hit.language
        if not language and path.suffix == ".py":
            language = "python"
        if language in languages:
            files.append((path, language))
    return files


def _files_to_read(
    named: list[tuple[PurePosixPath, str]],
    related: list[tuple[PurePosixPath, str]],
    question: str,
) -> tuple[list[tuple[PurePosixPath, str]], bool]:
    """Prefer a file named in the question, then one found by both lookups.

    Dozens of scattering models define ``Fq``. A question about a sphere should
    reach sphere.c even when it comes last in path order, or past the
    definitions row limit, as long as either lookup found it.

    Returns:
        At most :data:`MAX_FILES` files, and whether more were left unread.
    """
    words = set(re.findall(r"\w+", question.casefold()))
    mentioned = [item for item in named + related if item[0].stem.casefold() in words]
    both = [item for item in related if item in named]
    ordered = list(dict.fromkeys(mentioned + both + named + related))
    return ordered[:MAX_FILES], len(ordered) > MAX_FILES


def _excerpts(request: _Request, *, documentation: bool) -> tuple[list[dict], bool]:
    """Up to :data:`EXCERPTS` checked excerpts; truncated if another one checks out."""
    hits = request.hits()
    if documentation:
        hits = [hit for hit in hits if (hit.extra or {}).get("is_doc")]

    texts: dict[str, str | None] = {}
    records: list[dict] = []
    cut = False
    for hit in hits:
        record = _checked_excerpt(request.source, request.repo_id, hit, texts)
        if record is None:
            continue
        if record == _TOO_LONG:
            cut = True
            continue
        if len(records) == EXCERPTS:
            return records, True
        records.append(record)
    return records, cut


#: Returned by :func:`_checked_excerpt` for a checked match that whole lines
#: cannot show within MAX_EXCERPT_CHARS, e.g. one deep inside a long JSON line.
_TOO_LONG: dict = {"too_long": True}


def _line_of(text: str, offset: int) -> int:
    """The line a character falls on, counted from 1 -- ingestion's numbering."""
    return text.count("\n", 0, offset) + 1


def _checked_excerpt(
    source: IndexedSource, repo_id: str, hit: SearchHit, texts: dict[str, str | None]
) -> dict | None:
    """The hit's lines from git, or None unless the commit holds exactly what was indexed.

    The indexed text must sit at the indexed offsets, and the indexed line range
    must be the one those offsets fall on. The chunk's symbol and language are
    not returned: they come from the index, and nothing here checks them
    against the file.

    Returns:
        The record; None if the commit does not hold the indexed text; or
        :data:`_TOO_LONG` if it does but the excerpt, which starts at its first
        line, could not reach the match's end within MAX_EXCERPT_CHARS.
    """
    extra = hit.extra or {}
    start_index = extra.get("start_index")
    end_index = extra.get("end_index")
    first = extra.get("start_line")
    last = extra.get("end_line")
    path = hit.source_uri
    if not (
        path
        and isinstance(start_index, int)
        and isinstance(end_index, int)
        and isinstance(first, int)
        and isinstance(last, int)
    ):
        return None
    if path not in texts:
        texts[path] = source.read(path)
    text = texts[path]
    if (
        text is None
        or not 0 <= start_index < end_index <= len(text)
        or text[start_index:end_index] != hit.text
        or (first, last) != (_line_of(text, start_index), _line_of(text, end_index - 1))
    ):
        return None
    line_start = text.rfind("\n", 0, start_index) + 1
    if end_index - line_start > MAX_EXCERPT_CHARS:
        return _TOO_LONG
    excerpt = "\n".join(text.split("\n")[first - 1 : last])
    return {
        "kind": "excerpt",
        "checked": "text",
        "path": citation_path(repo_id, path),
        "start_line": first,
        "end_line": last,
        "excerpt": excerpt[:MAX_EXCERPT_CHARS],
        "truncated": len(excerpt) > MAX_EXCERPT_CHARS,
        "is_doc": bool(extra.get("is_doc")),
    }


# --------------------------------------------------------------------------- #
# search-text
# --------------------------------------------------------------------------- #


def search_text(
    store: ReadableStore,
    clones: Path,
    repo_id: str,
    text: str,
    path_glob: str = "",
    deadline: Deadline | None = None,
) -> dict:
    """Lines holding ``text``, literally, in one repository at its active commit.

    Only files ``read-file`` would serve are searched: ordinary files the
    commit lists, of at most 512 KiB, whose path fits :data:`MAX_PATH_CHARS`.
    A link, a submodule, a larger file, a longer path or a file only in the
    clone's folder contributes neither its name nor a line. A file holding a
    NUL byte is skipped as binary, judged from the committed bytes alone, so
    attributes in the clone's folder change nothing. Line numbers and text are
    those ``read-file`` shows.

    Args:
        store: The reader; codes-mcp passes a code-only one.
        clones: The directory holding one clone per repository id.
        repo_id: The repository to search.
        text: One line of text, matched exactly, case included.
        path_glob: Only paths, relative to the repository's root, matching
            this pattern, e.g. ``*.py`` or ``src/jscatter/*``; ``*`` also
            matches ``/``. Empty for all.
        deadline: When git must stop. None means its own limit per command.

    Returns:
        ``{"repo_id", "revision", "status", "truncated", "matches"}``, each
        match ``{"path", "start_line", "end_line", "column", "excerpt",
        "truncated"}``, in path then line order. ``truncated`` on the answer
        means matches were left out: more than :data:`MAX_MATCHES` in all, or
        more than :data:`MAX_MATCHES_PER_FILE` in one of several files; a search
        that matches one file shows up to :data:`MAX_MATCHES` of its lines, so
        ``path_glob`` can narrow a cut search. On a match, its ``excerpt``
        shows only part of a long line, around the match at ``column``
        (counted from 1).

    Raises:
        BadArgument: If an argument is malformed.
        OutOfTime: If ``deadline`` passes.
    """
    if (
        not text.strip()
        or len(text) > MAX_TEXT_CHARS
        # Lines are matched one at a time, so a line break never matches, and
        # git and the decoded text would disagree on other control characters
        # and on the replacement character that stands for undecodable bytes.
        or any(unicodedata.category(ch) == "Cc" or ch == "\ufffd" for ch in text)
    ):
        raise BadArgument(
            f"text must be one line of 1 to {MAX_TEXT_CHARS} characters, "
            "not only spaces"
        )
    if len(path_glob) > MAX_GLOB_CHARS or any(
        unicodedata.category(ch) == "Cc" for ch in path_glob
    ):
        raise BadArgument(f"path_glob must be at most {MAX_GLOB_CHARS} characters")

    status, revision, source = _open(store, clones, repo_id, deadline=deadline)
    answer = {
        "repo_id": repo_id,
        "revision": revision,
        "status": status,
        "truncated": False,
        "matches": [],
    }
    if source is None:
        return answer
    try:
        # The file rules first, so git searches nothing read-file would refuse.
        searched = [
            entry
            for entry in source.files()
            if entry.size <= DEFAULT_MAX_BYTES
            and len(citation_path(repo_id, entry.path)) <= MAX_PATH_CHARS
            and (not path_glob or fnmatchcase(entry.path, path_glob))
        ]
        matches, truncated = _matches(
            source, source.grep(text, searched), repo_id, text
        )
    except GitError:
        return answer | {"status": "missing_commit"}
    # The index may have moved while the files were read.
    if store.get_structure(repo_id, revision=revision) is None:
        return answer | {"status": "retry"}
    return answer | {
        "status": "ok" if matches else "empty",
        "truncated": truncated,
        "matches": matches,
    }


def _matches(
    source: IndexedSource, entries: list[Entry], repo_id: str, text: str
) -> tuple[list[dict], bool]:
    """The matching lines of ``entries``, and whether any were left out.

    One file with matches shows up to :data:`MAX_MATCHES` of its lines; with
    several, each shows up to :data:`MAX_MATCHES_PER_FILE`. Files are read in
    order until the answer is known to be cut.
    """
    files: list[tuple[Entry, list[tuple[int, str]]]] = []
    for entry, content in source.read_many(entries, batch_bytes=SEARCH_READ_BYTES):
        if "\0" in content:
            continue  # binary, judged from the commit's bytes alone
        lines = content.split("\n")
        # A final newline ends the last line; it does not start another.
        if lines and lines[-1] == "":
            lines.pop()
        # One more than can be shown, to know whether any were left out.
        found = list(
            islice(
                ((n, line) for n, line in enumerate(lines, 1) if text in line),
                MAX_MATCHES + 1,
            )
        )
        if not found:
            continue
        files.append((entry, found))
        shown = sum(min(len(hits), MAX_MATCHES_PER_FILE) for _, hits in files)
        if len(files) > 1 and shown > MAX_MATCHES:
            break
    per_file = MAX_MATCHES if len(files) == 1 else MAX_MATCHES_PER_FILE
    kept = [(entry, line) for entry, found in files for line in found[:per_file]]
    truncated = len(kept) > MAX_MATCHES or any(
        len(found) > per_file for _, found in files
    )
    return [
        _match(repo_id, entry, number, line, text)
        for entry, (number, line) in kept[:MAX_MATCHES]
    ], truncated


def _match(repo_id: str, entry: Entry, number: int, line: str, text: str) -> dict:
    """One matching line, or a window of a long one around its match."""
    column = line.index(text)
    excerpt, cut = line, False
    if len(line) > MAX_MATCH_CHARS:
        # The match itself always fits.
        start = max(0, min(column - 100, len(line) - MAX_MATCH_CHARS))
        excerpt, cut = line[start : start + MAX_MATCH_CHARS], True
    return {
        "path": citation_path(repo_id, entry.path),
        "start_line": number,
        "end_line": number,
        "column": column + 1,
        "excerpt": excerpt,
        "truncated": cut,
    }


# --------------------------------------------------------------------------- #
# read-file
# --------------------------------------------------------------------------- #


def read_file(
    store: ReadableStore,
    clones: Path,
    file_path: str,
    offset: int = 0,
    limit: int = 100,
    expected_revision: str | None = None,
    deadline: Deadline | None = None,
) -> dict:
    """Numbered lines of one file at its repository's active commit.

    Args:
        store: The reader; codes-mcp passes a code-only one.
        clones: The directory holding one clone per repository id.
        file_path: ``/repos/<repo_id>/<path>``, as evidence gives it.
        offset: The first line to return, counted from 0.
        limit: How many lines to return, at most :data:`MAX_LINES`.
        expected_revision: The revision the caller's evidence came from. If the
            index has moved since, the answer is ``retry``, never another
            commit's text.
        deadline: When git must stop. None means its own limit per command.

    Returns:
        ``{"path", "revision", "status", "start_line", "end_line",
        "total_lines", "truncated", "content"}``. ``status`` is also
        ``not_found`` for a path that is not ``/repos/<repo_id>/<file>`` or not
        an ordinary file at the commit, ``too_large`` for a file over 512 KiB,
        and ``out_of_range`` for an ``offset`` past the last line, which
        answers with ``total_lines`` and no content. An empty file answers
        ``ok`` with empty content and no line range.

    Raises:
        BadArgument: If ``offset`` or ``limit`` is out of range.
        OutOfTime: If ``deadline`` passes.
    """
    if offset < 0 or limit < 1:
        raise BadArgument("offset must be 0 or more, and limit 1 or more")
    answer: dict = {
        "path": file_path,
        "revision": None,
        "status": "not_found",
        "truncated": False,
    }
    prefix = "/repos/"
    repo_id, _, path = file_path.removeprefix(prefix).partition("/")
    if not file_path.startswith(prefix) or not repo_id:
        return answer

    status, revision, source = _open(
        store, clones, repo_id, expected_revision, deadline
    )
    answer |= {"status": status, "revision": revision}
    if source is None:
        return answer
    if not path:
        return answer | {"status": "not_found"}

    try:
        entry = source.entry(path)
        if entry is None:
            return answer | {"status": "not_found"}
        if entry.size > DEFAULT_MAX_BYTES:
            return answer | {"status": "too_large"}
        text = source.read(path)
    except GitError:
        return answer | {"status": "missing_commit"}
    if text is None:
        return answer | {"status": "not_found"}
    # The index may have moved while the file was read: this text is then no
    # longer what the caller's evidence was checked against.
    if store.get_structure(repo_id, revision=revision) is None:
        return answer | {"status": "retry"}

    lines = text.split("\n")
    # A final newline ends the last line; it does not start another.
    if lines and lines[-1] == "":
        lines.pop()
    if offset >= len(lines) and lines:
        return answer | {"status": "out_of_range", "total_lines": len(lines)}
    shown = lines[offset : offset + min(limit, MAX_LINES)]
    truncated = limit > MAX_LINES and offset + MAX_LINES < len(lines)
    numbered = []
    for number, line in enumerate(shown, start=offset + 1):
        if len(line) > MAX_LINE_CHARS:
            line = line[:MAX_LINE_CHARS]
            truncated = True
        numbered.append(f"{number:6d}\t{line}")
    return answer | {
        "status": "ok",
        "start_line": offset + 1 if shown else None,
        "end_line": offset + len(shown) if shown else None,
        "total_lines": len(lines),
        "truncated": truncated,
        "content": "\n".join(numbered),
    }
