"""The code repositories and nothing else: the reader codes-mcp is given.

What codes-mcp returns goes to whatever model an institute member's agent runs,
cloud models included. The rule for what may go is that it belongs to a source
whose category is ``code``, at that source's active revision. This reader puts
that rule into the SQL of every query it runs, so a document or a stale
revision in the same database cannot reach a tool through a forgotten filter, a
caller's argument, or a filter applied in Python after the fact.

It implements the reads of :class:`~juena_rag.store.base.ReadableStore`, so code
written against that protocol runs on it unchanged, and it has no writes. It
borrows an open :class:`~juena_rag.store.pgvector.Store`'s pool and embedder, so
the service holds one pool however many readers it serves.
"""

from collections.abc import Callable, Sequence
from typing import LiteralString

from pgvector import Vector
from psycopg.rows import dict_row

from juena_rag.deadline import Deadline
from juena_rag.schema.boundary import DefinitionsRequest
from juena_rag.schema.models import DefinitionHit, SearchHit, SearchResult, SourceRow
from juena_rag.store.base import StoreStatus
from juena_rag.store.pgvector import Store, _definitions_sql, _search_sql
from juena_rag.store.waits import connection_until, stop_at

#: A ``sources`` row (aliased ``s``) codes-mcp may serve.
_ACTIVE_CODE_SOURCE: LiteralString = (
    "s.category = 'code' AND s.active_revision IS NOT NULL"
)

#: A source's row, with the number of its chunks at the active revision.
_SOURCE_ROWS: LiteralString = f"""
    SELECT s.*,
           (SELECT count(*) FROM chunks c
            WHERE c.source_id = s.source_id
              AND c.source_revision = s.active_revision
              AND c.category = 'code') AS chunk_count
    FROM sources s
    WHERE {_ACTIVE_CODE_SOURCE}"""


#: Counts for :meth:`CodeStore.status`.
_STATUS: LiteralString = f"""SELECT count(DISTINCT s.source_id), count(c.chunk_id),
               coalesce(array_agg(DISTINCT c.embedding_model)
                        FILTER (WHERE c.embedding_model IS NOT NULL),
                        ARRAY[]::text[])
        FROM sources s
        LEFT JOIN chunks c ON c.source_id = s.source_id
            AND c.source_revision = s.active_revision
            AND c.category = 'code'
        WHERE {_ACTIVE_CODE_SOURCE}"""


class CodeStore:
    """Read-only view of a store, limited in SQL to active code sources.

    Args:
        store: An open store. This reader uses its connection pool and default
            ``k`` and ``n``; it never writes through it.
        embed: What embeds a question, if not the store's own embedder. It must
            make the store's vectors, from the same model at the same width.
        deadline: When every database wait must stop; see :meth:`within`.
    """

    def __init__(
        self,
        store: Store,
        *,
        embed: Callable[[str], list[float]] | None = None,
        deadline: Deadline | None = None,
    ) -> None:
        self._store = store
        self._embed = embed
        self._deadline = deadline

    def within(
        self, deadline: Deadline, embed: Callable[[str], list[float]]
    ) -> "CodeStore":
        """This reader for one piece of work that must stop at ``deadline``.

        Its reads raise :class:`~juena_rag.deadline.OutOfTime` rather than wait
        longer for a connection, a lock or a slow query.

        Args:
            deadline: When to stop.
            embed: Embeds a question, and must itself stop by the deadline.
        """
        return CodeStore(self._store, embed=embed, deadline=deadline)

    def list_sources(self) -> list[SourceRow]:
        """List the code sources that have an active revision.

        Returns:
            Every such source, newest first.
        """
        with (
            connection_until(self._store._pool, self._deadline) as connection,
            connection.cursor(row_factory=dict_row) as cursor,
        ):
            stop_at(connection, self._deadline)
            cursor.execute(_SOURCE_ROWS + " ORDER BY s.updated_at DESC, s.source_id")
            return [SourceRow.model_validate(row) for row in cursor.fetchall()]

    def get_structure(
        self, source_id: str, *, revision: str | None = None
    ) -> SourceRow | None:
        """Look up one code source, if it is still at the revision asked for.

        Args:
            source_id: The source's id.
            revision: The revision the caller holds. None means whichever
                revision is active.

        Returns:
            The source's row, or None if it is absent, not a code source, has
            no active revision, or has moved on.
        """
        with (
            connection_until(self._store._pool, self._deadline) as connection,
            connection.cursor(row_factory=dict_row) as cursor,
        ):
            stop_at(connection, self._deadline)
            cursor.execute(
                _SOURCE_ROWS + " AND s.source_id = %(source_id)s"
                " AND (%(revision)s::text IS NULL OR s.active_revision = %(revision)s)",
                {"source_id": source_id, "revision": revision},
            )
            row = cursor.fetchone()
        return SourceRow.model_validate(row) if row else None

    def definitions(
        self, names: Sequence[str], *, sources: Sequence[str], limit: int = 50
    ) -> list[DefinitionHit]:
        """Find exact names at the active revision of code sources only.

        Args:
            names: Bare or fully qualified names, in preference order.
            sources: Repository IDs to search.
            limit: Maximum number of declarations to return.

        Returns:
            Matching file and line ranges, with full-name matches first.
        """
        request = DefinitionsRequest(
            names=list(names), sources=list(sources), limit=limit
        )
        params = request.model_dump()
        params["lowered"] = [name.lower() for name in request.names]
        with (
            connection_until(self._store._pool, self._deadline) as connection,
            connection.cursor(row_factory=dict_row) as cursor,
        ):
            stop_at(connection, self._deadline)
            cursor.execute(_definitions_sql(code_only=True), params)
            return [DefinitionHit.model_validate(row) for row in cursor.fetchall()]

    def search(
        self,
        query: str,
        *,
        sources: Sequence[str] | None = None,
        categories: Sequence[str] | None = None,
        chunk_kinds: Sequence[str] | None = None,
        k: int | None = None,
        n: int | None = None,
        rerank: bool = False,
    ) -> SearchResult:
        """Find the closest code chunks at their source's active revision.

        An empty ``sources``, or ``categories`` without ``"code"``, can match
        nothing, so it answers empty without embedding the query.

        Args:
            query: The question.
            sources: Only these source ids. None means every code source.
            categories: Accepted for the protocol; only ``"code"`` can match.
            chunk_kinds: Only these chunk kinds. None means all.
            k: How many candidates the index retrieves. None means the
                store's ``k``.
            n: How many hits to return. None means the store's ``n``.
            rerank: Must be False: this reader runs no reranking model.

        Returns:
            The hits and their sources, every one an active code source at the
            hits' revision. A hit whose source moved to another revision
            before its metadata was read is left out.

        Raises:
            ValueError: If ``n`` exceeds ``k``, or ``rerank`` is asked for.
        """
        if rerank:
            raise ValueError("The code-only reader does not rerank.")
        k = self._store.k if k is None else k
        n = self._store.n if n is None else n
        if n > k:
            raise ValueError(f"n={n} exceeds k={k}")
        if (sources is not None and not sources) or (
            categories is not None and "code" not in categories
        ):
            return SearchResult()

        embed = self._embed or self._store._embedder.embed_query
        parameters = {
            "query": Vector(embed(query)),
            "sources": list(sources) if sources is not None else None,
            "categories": ["code"],
            "chunk_kinds": list(chunk_kinds) if chunk_kinds is not None else None,
            "k": k,
            "n": n,
        }
        with (
            connection_until(self._store._pool, self._deadline) as connection,
            connection.cursor(row_factory=dict_row) as cursor,
        ):
            cursor.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(k),))
            stop_at(connection, self._deadline)
            cursor.execute(
                _search_sql(self._store._dimension, code_only=True), parameters
            )
            hits = [SearchHit.model_validate(row) for row in cursor.fetchall()]
            found = sorted({(hit.source_id, hit.source_revision) for hit in hits})
            documents: list[SourceRow] = []
            if found:
                # Each source at exactly its hits' revision. Without a shared
                # snapshot the two queries can see different commits, and a
                # source that moved in between must not describe older hits.
                stop_at(connection, self._deadline)
                cursor.execute(
                    _SOURCE_ROWS + " AND (s.source_id, s.active_revision) IN"
                    " (SELECT * FROM unnest(%s::text[], %s::text[]))"
                    " ORDER BY s.source_id",
                    ([pair[0] for pair in found], [pair[1] for pair in found]),
                )
                documents = [SourceRow.model_validate(row) for row in cursor.fetchall()]
        described = {(doc.source_id, doc.active_revision) for doc in documents}
        hits = [
            hit for hit in hits if (hit.source_id, hit.source_revision) in described
        ]
        return SearchResult(sources=documents, hits=hits)

    def status(self) -> StoreStatus:
        """Count the active code sources and their chunks at the active revision.

        Returns:
            The width, the counts and the embedding models in use.
        """
        with connection_until(self._store._pool, self._deadline) as connection:
            stop_at(connection, self._deadline)
            row = connection.execute(_STATUS).fetchone()
        assert row is not None  # an aggregate without GROUP BY gives one row
        return StoreStatus(
            dimension=self._store._dimension,
            sources=row[0],
            chunks=row[1],
            embedding_models=sorted(row[2]),
        )

    def ping(self) -> None:
        """Reach the database and come straight back. Raises if it cannot."""
        self._store.ping()
