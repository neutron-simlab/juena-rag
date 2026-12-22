"""Reading indexed repositories at the commit they were indexed at.

Shared by ingestion and codes-mcp, so what is stored and what is served come
from the same files. :mod:`~juena_rag.repos.source` is standard library only;
:mod:`~juena_rag.repos.evidence` answers codes-mcp's four tools::

    from juena_rag.repos import IndexedSource
    from juena_rag.repos.evidence import (
        query_repo,
        read_file,
        resolve_repo_id,
        search_text,
    )
"""

from juena_rag.repos.source import (
    DEFAULT_MAX_BYTES,
    Entry,
    GitError,
    IndexedSource,
    decode,
)

__all__ = ["DEFAULT_MAX_BYTES", "Entry", "GitError", "IndexedSource", "decode"]
