"""Reading indexed repositories at the commit they were indexed at.

Shared by ingestion and, later, by codes-mcp, so what is stored and what is served
come from the same files. Standard library only::

    from juena_rag.repos import IndexedSource
"""

from juena_rag.repos.source import DEFAULT_MAX_BYTES, Entry, IndexedSource, decode

__all__ = ["DEFAULT_MAX_BYTES", "Entry", "IndexedSource", "decode"]
