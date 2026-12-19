"""Keep the same declarations for a fresh ingest and an existing corpus."""

import os
import re
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

from juena_rag.parsers import OUTLINERS, Definition, outline
from juena_rag.schema.models import CodeDefinition

if TYPE_CHECKING:
    from psycopg import Connection

# LaTeX's outline describes headings, which stay on the text chunks.
CODE_LANGUAGES = OUTLINERS.keys() - {"latex"}


def code_definitions(
    path: str, language: str, parsed: list[Definition]
) -> list[CodeDefinition]:
    """Attach the file and language to each code declaration in an outline."""
    if language not in CODE_LANGUAGES:
        return []
    return [
        CodeDefinition(
            source_uri=path,
            language=language,
            name=item.name,
            dotted=item.dotted,
            start_line=item.start_line,
            end_line=item.end_line,
        )
        for item in parsed
    ]


def _read_definitions(
    root: Path, revision: str, files: list[tuple[str, str]]
) -> list[CodeDefinition]:
    """Read one Git blob at a time, independent of the working tree."""
    if not (root / ".git").exists():
        raise ValueError(f"No local clone at {root}")
    if not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", revision):
        raise ValueError(f"Expected a full Git commit for {root.name}")
    definitions = []
    with subprocess.Popen(
        [
            "git",
            "--no-replace-objects",
            "-C",
            str(root),
            "cat-file",
            "--batch",
            "--follow-symlinks",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env={**os.environ, "GIT_NO_LAZY_FETCH": "1"},
    ) as git:
        assert git.stdin is not None and git.stdout is not None
        for path, language in files:
            if not path or "\n" in path or "\r" in path:
                raise ValueError(f"Invalid indexed path {path!r}")
            git.stdin.write(f"{revision}:{path}\n".encode())
            git.stdin.flush()
            # Only a blob has this header. Missing files and links outside the
            # commit must abort the repository before we replace any rows.
            header = git.stdout.readline().split()
            if len(header) != 3 or header[1] != b"blob":
                raise ValueError(f"Cannot read {root.name} at {revision}:{path}")
            data = git.stdout.read(int(header[2]))
            if git.stdout.read(1) != b"\n":
                raise ValueError(f"Incomplete Git output for {path}")
            source = (
                data.decode(errors="replace").replace("\r\n", "\n").replace("\r", "\n")
            )
            definitions.extend(
                code_definitions(path, language, outline(language, source))
            )
    if git.returncode:
        raise ValueError(f"Git failed to read {root.name} at {revision}")
    return definitions


def backfill_definitions(
    connection: "Connection", repository: str, cache_dir: Path
) -> int:
    """Rebuild only the active revision's declarations from its indexed paths.

    Args:
        connection: A connection to the migrated RAG database.
        repository: ID of an existing code source.
        cache_dir: Directory containing the local clones.

    Returns:
        Number of definitions stored for this revision.

    Raises:
        ValueError: The repository or an indexed file is unavailable.
    """
    from juena_rag.store.pgvector import insert_definitions

    if not repository or Path(repository).name != repository or repository == "..":
        raise ValueError(f"Invalid repository ID {repository!r}")
    with connection.transaction():
        # Serialize writes to this source while the files are being parsed.
        row = connection.execute(
            "SELECT active_revision FROM sources "
            "WHERE source_id = %s AND category = 'code' FOR UPDATE",
            (repository,),
        ).fetchone()
        if not row or not row[0]:
            raise ValueError(f"No active code revision for {repository!r}")
        revision = row[0]
        files = connection.execute(
            """SELECT DISTINCT source_uri, language FROM chunks
               WHERE source_id = %s AND source_revision = %s AND language = ANY(%s)
               ORDER BY source_uri, language""",
            (repository, revision, sorted(CODE_LANGUAGES)),
        ).fetchall()
        definitions = _read_definitions(cache_dir / repository, revision, files)
        connection.execute(
            "DELETE FROM definitions WHERE source_id = %s AND source_revision = %s",
            (repository, revision),
        )
        return insert_definitions(connection, repository, revision, definitions)
