"""The words the schema uses, and the pure functions that derive values.

Imports nothing else in this package, so it is the safest place to look first.
"""

import hashlib
import re
from typing import Literal

#: Bumped when the meaning of a stored row changes. Written onto every chunk.
SCHEMA_VERSION = 1

#: What the stored original is. The retrieval agent branches on it.
ArtifactFormat = Literal["docling-json", "markdown"]

#: The shape of a chunk's content -- a separate axis from ``category``, since a
#: table appears in papers, manuals and code READMEs alike.
#:
#: ``"table"`` covers a whole table and a window of its rows alike. How many rows
#: go in a chunk is a chunking decision, and chunking is the caller's job.
ChunkKind = Literal["text", "table", "equation", "code_block"]

#: The chunk fields with a real database column. Everything else goes to ``extra``.
#:
#: Listed explicitly rather than derived from ``Chunk.model_fields``: ``table``,
#: ``equation``, ``heading_path`` and the line range are declared on ``Chunk`` and
#: have no column, so deriving it would drop them silently.
#:
#: ``category`` is here even though the base ``Chunk`` has no such field. Every
#: registered subclass pins one, and it does have a column -- leaving it out would
#: store the same string twice on every row.
CHUNK_COLUMNS = frozenset({"text", "source_uri", "language", "chunk_kind", "category"})

#: What an ISBN and a DOI are stored under each a URI
ISBN_PREFIX = "urn:isbn:"
DOI_PREFIX = "https://doi.org/"

_ISBN_PREFIX = re.compile(r"^urn:isbn:", re.IGNORECASE)
# Every common way a DOI is written, so pasting one never doubles the prefix.
_DOI_PREFIX = re.compile(r"^(?:doi:|https?://(?:dx\.)?doi\.org/)", re.IGNORECASE)


def derive_chunk_id(source_id: str, source_revision: str, chunk_index: int) -> str:
    """A stable id for one chunk of one revision of one source.

    Deterministic, so re-ingesting the same input updates rows rather than
    duplicating them. The revision is part of it, which is what lets a new
    revision be written beside the old one.

    Args:
        source_id: The source's id.
        source_revision: The revision the chunk belongs to.
        chunk_index: The chunk's position within the source.

    Returns:
        A SHA-256 hex digest of the three values.
    """
    # NUL-separated so ("ab", "c", 1) cannot collide with ("a", "bc", 1).
    joined = "\x00".join((source_id, source_revision, str(chunk_index)))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def compute_content_hash(text: str) -> str:
    """Hash a chunk's text, for detecting that content changed.

    Args:
        text: The chunk's text.

    Returns:
        A SHA-256 hex digest of the text.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def isbn_urn(isbn: str) -> str:
    """Write an ISBN as a URN: ``9780131103627`` -> ``urn:isbn:9780131103627``.

    Args:
        isbn: The ISBN, bare or already a URN.

    Returns:
        The ISBN prefixed with :data:`ISBN_PREFIX`.

    Raises:
        ValueError: If nothing is left once the prefix is removed.
    """
    return ISBN_PREFIX + _strip_prefix(_ISBN_PREFIX, isbn, "isbn")


def doi_url(doi: str) -> str:
    """Write a DOI as a URL: ``10.1000/182`` -> ``https://doi.org/10.1000/182``.

    Args:
        doi: The DOI, bare, as ``doi:…``, or as a ``doi.org`` or ``dx.doi.org``
            URL.

    Returns:
        The DOI prefixed with :data:`DOI_PREFIX`.

    Raises:
        ValueError: If nothing is left once the prefix is removed.
    """
    return DOI_PREFIX + _strip_prefix(_DOI_PREFIX, doi, "doi")


def _strip_prefix(prefix: re.Pattern[str], value: str, name: str) -> str:
    """Remove ``prefix`` and surrounding whitespace, refusing an empty result."""
    bare = prefix.sub("", value.strip()).strip()
    if not bare:
        raise ValueError(f"`{name}` is empty: {value!r}")
    return bare


def check_range(
    start: int | None, end: int | None, start_name: str, end_name: str
) -> None:
    """Raise unless a start/end pair describes a range.

    A start alone is fine; an end alone is not, and neither is an end before its
    start. Used for lines on any chunk and character offsets on a code chunk.

    Args:
        start: The start value, or None.
        end: The end value, or None.
        start_name: The start field's name, for the error message.
        end_name: The end field's name, for the error message.

    Raises:
        ValueError: If ``end`` is set without ``start``, or is before it.
    """
    if end is not None and start is None:
        raise ValueError(f"`{end_name}` is set but `{start_name}` is not")
    if start is not None and end is not None and start > end:
        raise ValueError(
            f"`{start_name}` ({start}) is after `{end_name}` ({end}) -- "
            "the range is empty"
        )
