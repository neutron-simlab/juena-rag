"""Reading and writing the corpus through one store.

Needs the ``[store]`` extra, which is why nothing in ``store/__init__.py`` imports
it: creating the table works on the base install, talking to it does not. The
table itself is created once by :func:`juena_rag.store.schema.apply_ddl`, never
here, so a service cannot quietly create a wrong one at startup.
"""

from collections.abc import Sequence
from typing import Any, LiteralString, Self

from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg import Connection
from psycopg.rows import dict_row
from psycopg.types.json import Json
from psycopg_pool import ConnectionPool

from juena_rag.embedding.base import Embedder
from juena_rag.reranking.base import Reranker, RerankFailed
from juena_rag.schema.boundary import ChunkBatch, DefinitionsRequest
from juena_rag.schema.models import (
    CodeDefinition,
    DefinitionHit,
    SearchHit,
    SearchResult,
    SourceMetadata,
    SourceRow,
)
from juena_rag.store.base import (
    DEFAULT_K,
    DEFAULT_N,
    DEFAULT_RERANK_CANDIDATES,
    DimensionMismatch,
    SourceNotFound,
    StoreError,
    StoreStatus,
)
from juena_rag.store.rows import CHUNK_INSERT_COLUMNS, chunk_rows, source_row


class Store:
    """The pgvector-backed store with one pool and one embedder.

    Opens its own connection pool from ``dsn`` and configures each connection once
    -- the pgvector type adapters, and the iterative-scan setting a filtered vector
    search silently needs. Close it, or use it as a context manager.
    """

    def __init__(
        self,
        dsn: str,
        *,
        embedder: Embedder,
        reranker: Reranker | None = None,
        k: int = DEFAULT_K,
        n: int = DEFAULT_N,
        rerank_candidates: int = DEFAULT_RERANK_CANDIDATES,
        min_size: int = 1,
        max_size: int = 4,
        check_dimension: bool = True,
        analyze_after_write: bool = True,
    ) -> None:
        """Initialize the store and open its connection pool.

        Args:
            dsn: The database connection string.
            embedder: Embeds chunks on the way in and every question.
            reranker: What re-orders candidates when a search passes
                ``rerank=True``. Optional: without one, such a search is refused
                rather than quietly answered in the other order.
            k: How many candidates the index retrieves when a search does not say.
            n: How many hits a search returns when it does not say.
            rerank_candidates: How many of the closest chunks the reranker
                re-reads.
            min_size: The fewest connections the pool keeps open.
            max_size: The most connections the pool opens.
            check_dimension: Compare the column's width to the embedder's now.
            analyze_after_write: Refresh the planner's statistics after every
                bulk write; see :meth:`_analyze`.

        Raises:
            StoreError: If the database still needs schema setup or migration.
            DimensionMismatch: If the column's width differs from the
                embedder's.
        """
        self._embedder = embedder
        self._dimension = embedder.metadata.dimension
        self.reranker = reranker
        self.k = k
        self.n = n
        self.rerank_candidates = rerank_candidates
        self._analyze_after_write = analyze_after_write

        self._pool = ConnectionPool(
            conninfo=dsn,
            min_size=min_size,
            max_size=max_size,
            configure=_configure_connection,
            open=False,
        )
        self._pool.open()

        # A constructor that raises leaves nobody holding the object, so nobody
        # can close the pool it already opened. Close it here or the connections
        # leak until the garbage collector happens to notice.
        try:
            if check_dimension:
                self._check_dimension()
        except Exception:
            self._pool.close()
            raise

    # ----------------------------------------------------------------- #
    # Lifecycle
    # ----------------------------------------------------------------- #

    def close(self) -> None:
        """Close every pooled connection. Safe to call twice."""
        self._pool.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _check_dimension(self) -> None:
        """Compare the column's width to the embedder's, once, at construction.

        Without it the mismatch surfaces as a failed ``INSERT`` -- correct, but
        six minutes into an ingest rather than at startup.
        """
        with self._pool.connection() as connection:
            row = connection.execute(
                "SELECT atttypmod, to_regclass('definitions') FROM pg_attribute "
                "WHERE attrelid = to_regclass('chunks') AND attname = 'embedding'"
            ).fetchone()
        if row is None:
            raise StoreError(
                "no `chunks` table here. Run `apply_ddl()` once against this "
                "database before opening a Store on it."
            )
        if row[1] is None:
            raise StoreError(
                "Missing definitions table. Run migrate_definitions() once, then "
                "run backfill-definitions for the indexed repositories."
            )
        # For a pgvector column `atttypmod` is the dimension itself, with none of
        # the offset that `varchar` and friends apply.
        column_width = row[0]
        if column_width != self._dimension:
            raise DimensionMismatch(
                f"the `embedding` column is vector({column_width}) but "
                f"{self._embedder.metadata.model!r} makes vectors of "
                f"{self._dimension}. The column's width is fixed when the table is "
                "created, so this is either the wrong database or the wrong model."
            )

    # ----------------------------------------------------------------- #
    # Writing
    # ----------------------------------------------------------------- #

    def register_source(self, metadata: SourceMetadata) -> None:
        """Declare a source before it has any content.

        Not needed before :meth:`replace_source`, which registers the source
        itself.

        Args:
            metadata: The source to declare.
        """
        with self._pool.connection() as connection:
            _upsert_source(connection, metadata)

    def replace_source(self, batch: ChunkBatch) -> str:
        """Replace a source's entire content, atomically.

        Readers see the old revision or the new one and never a half-built index.
        Embedding happens first, holding no connection; the delete, the insert and
        the move of ``active_revision`` then run in one short transaction, so a
        failure anywhere leaves the previous revision serving.

        Args:
            batch: The source and all of its chunks.

        Returns:
            The new revision.
        """
        vectors = self._embedder.embed_documents([chunk.text for chunk in batch.chunks])
        rows = chunk_rows(batch, vectors, self._embedder.metadata.model)
        revision = batch.source.revision

        with self._pool.connection() as connection, connection.transaction():
            _upsert_source(connection, batch.source)
            connection.execute(
                "DELETE FROM definitions WHERE source_id = %s",
                (batch.source.source_id,),
            )
            # Every chunk of the source goes, before the new ones arrive -- not
            # just the other revisions, and not after the insert.
            #
            # `chunk_id` hashes (source_id, revision, chunk_index), so re-running
            # this at an unchanged revision produces the ids already stored: a
            # delete of only `source_revision <> revision` would spare them and
            # the insert would hit the primary key. Deleting first also drops
            # rows past the end when a source gets shorter, which a
            # conflict-update alone would leave behind.
            #
            # The delete and the insert are one transaction, so a concurrent
            # reader sees the previous content until it commits.
            connection.execute(
                "DELETE FROM chunks WHERE source_id = %s", (batch.source.source_id,)
            )
            _insert_chunks(connection, rows)
            insert_definitions(
                connection, batch.source.source_id, revision, batch.definitions
            )
            connection.execute(
                "UPDATE sources SET active_revision = %s, updated_at = now() "
                "WHERE source_id = %s",
                (revision, batch.source.source_id),
            )
        self._analyze()
        return revision

    def upsert_chunks(self, batch: ChunkBatch) -> int:
        """Add or overwrite individual chunks without touching the rest.

        For incremental ingestion, where one file of many changed. ``chunk_index``
        is still position within the batch, so a caller must number a source's
        chunks continuously rather than restarting at zero per file.

        Args:
            batch: The source and the chunks to write.

        Returns:
            How many chunks were written.

        Raises:
            SourceNotFound: If the source does not exist yet.
        """
        vectors = self._embedder.embed_documents([chunk.text for chunk in batch.chunks])
        rows = chunk_rows(batch, vectors, self._embedder.metadata.model)
        if not rows:
            return 0

        with self._pool.connection() as connection, connection.transaction():
            if not _lock_source(connection, batch.source.source_id):
                raise SourceNotFound(
                    f"no source {batch.source.source_id!r}. upsert_chunks() changes "
                    "part of an existing source; use replace_source() to create one."
                )
            if batch.source.category == "code":
                # Replacing a chunk can change its file as well as its contents.
                # Invalidate the affected files before inserting their new outlines.
                connection.execute(
                    """DELETE FROM definitions
                       WHERE source_id = %s AND source_revision = %s
                         AND (source_uri = ANY(%s) OR source_uri IN
                              (SELECT source_uri FROM chunks WHERE chunk_id = ANY(%s)))""",
                    (
                        batch.source.source_id,
                        batch.source.revision,
                        [row["source_uri"] for row in rows],
                        [row["chunk_id"] for row in rows],
                    ),
                )
            _insert_chunks(connection, rows, on_conflict_update=True)
            insert_definitions(
                connection,
                batch.source.source_id,
                batch.source.revision,
                batch.definitions,
            )
        self._analyze()
        return len(rows)

    def _analyze(self) -> None:
        """Refresh the query planner's statistics after a bulk write.

        Without it the planner still believes its last sample (right after a
        first ingest, a nearly empty table) and answers a search by sorting every
        matching row instead of using the HNSW index. Autoanalyze catches up a
        minute or so later; these few milliseconds close that slow window.
        """
        if not self._analyze_after_write:
            return
        with self._pool.connection() as connection:
            connection.execute("ANALYZE chunks")
            connection.execute("ANALYZE definitions")

    def delete_chunks(self, source_id: str, *, uri: str) -> int:
        """Remove one file's chunks from a source.

        Args:
            source_id: The source's id.
            uri: The file's ``source_uri``.

        Returns:
            How many chunks were removed.
        """
        with self._pool.connection() as connection, connection.transaction():
            if not _lock_source(connection, source_id):
                return 0
            connection.execute(
                "DELETE FROM definitions WHERE source_id = %s AND source_uri = %s",
                (source_id, uri),
            )
            cursor = connection.execute(
                "DELETE FROM chunks WHERE source_id = %s AND source_uri = %s",
                (source_id, uri),
            )
            return cursor.rowcount

    def delete_source(self, source_id: str) -> bool:
        """Remove a source and every chunk of it. ``ON DELETE CASCADE`` does the chunks.

        Args:
            source_id: The source's id.

        Returns:
            True if the source existed.
        """
        with self._pool.connection() as connection:
            cursor = connection.execute(
                "DELETE FROM sources WHERE source_id = %s", (source_id,)
            )
            return cursor.rowcount > 0

    # ----------------------------------------------------------------- #
    # Reading
    # ----------------------------------------------------------------- #

    def definitions(
        self, names: Sequence[str], *, sources: Sequence[str], limit: int = 50
    ) -> list[DefinitionHit]:
        """Find exact names in the active repository revisions without embedding.

        Fortran ignores letter case, so its declarations also match in any case;
        the exact spelling still ranks first. Other languages match exactly.

        Args:
            names: Bare or fully qualified names, in preference order.
            sources: Repository IDs to search.
            limit: Maximum number of declarations to return across all sources.

        Returns:
            Matching file and line ranges, with full-name matches first.
        """
        request = DefinitionsRequest(names=names, sources=sources, limit=limit)
        params = request.model_dump()
        params["lowered"] = [name.lower() for name in request.names]
        with (
            self._pool.connection() as connection,
            connection.cursor(row_factory=dict_row) as cursor,
        ):
            # No index covers lower(); scanning one repository's rows costs
            # about 3 ms on the largest one, so none is added.
            cursor.execute(_definitions_sql(), params)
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
        """Find the ``n`` chunks closest to ``query``, among ``k`` the index retrieved.

        Every filter here is applied inside the SQL, never after it: filtering a
        result set in Python leaks through the count and the ordering.

        With ``rerank``, the database returns ``rerank_candidates`` chunks instead
        of ``n``, the reranker re-reads them with the question, and its best ``n``
        come back with a ``rerank_score``. If the reranking model cannot answer,
        the search still does, in vector-distance order, with ``rerank_error``
        saying why.

        Args:
            query: The question.
            sources: Only these source ids. None means all.
            categories: Only these categories. None means all.
            chunk_kinds: Only these chunk kinds. None means all.
            k: How many candidates the index retrieves. None means the
                store's ``k``.
            n: How many hits to return. None means the store's ``n``.
            rerank: Have the reranker re-order the closest candidates first.

        Returns:
            The hits and the documents they came from.

        Raises:
            ValueError: If ``n`` exceeds ``k``, or ``rerank`` is asked for and
                the store has no reranker.
        """
        k = self.k if k is None else k
        n = self.n if n is None else n
        if n > k:
            raise ValueError(
                f"n={n} exceeds k={k}: the database retrieves k candidates and only "
                "those can be returned, so asking for more yields fewer, quietly."
            )
        if rerank and self.reranker is None:
            # A setup mistake, not a model being down, so it is refused (a 400
            # over HTTP) rather than answered in an order the caller did not ask for.
            raise ValueError(
                "rerank=True, but this store was built without a reranker. Pass "
                "one -- BlabladorReranker.from_env() in production."
            )

        # The reranker needs more than `n` to choose from -- but never more than
        # the `k` the index retrieved.
        wanted = min(max(n, self.rerank_candidates), k) if rerank else n

        embedded = Vector(self._embedder.embed_query(query))
        parameters = {
            "query": embedded,
            "sources": list(sources) if sources is not None else None,
            "categories": list(categories) if categories is not None else None,
            "chunk_kinds": list(chunk_kinds) if chunk_kinds is not None else None,
            "k": k,
            "n": wanted,
        }

        with (
            self._pool.connection() as connection,
            connection.cursor(row_factory=dict_row) as cursor,
        ):
            # Transaction-local, so it cannot leak onto the next borrower of this
            # pooled connection. `set_config` rather than `SET` because only the
            # function form takes a parameter.
            cursor.execute("SELECT set_config('hnsw.ef_search', %s, true)", (str(k),))
            cursor.execute(_search_sql(self._dimension), parameters)
            hits = [SearchHit.model_validate(row) for row in cursor.fetchall()]

            # The same cursor: its first result set is already drained, and one
            # extra round trip for the documents beats repeating them per hit.
            found = sorted({hit.source_id for hit in hits})
            documents: list[SourceRow] = []
            if found:
                cursor.execute(
                    "SELECT s.*, "
                    "  (SELECT count(*) FROM chunks WHERE source_id = s.source_id) "
                    "    AS chunk_count "
                    "FROM sources s "
                    "WHERE s.source_id = ANY(%s)",
                    (found,),
                )
                documents = [SourceRow.model_validate(row) for row in cursor.fetchall()]

        # Outside the `with` on purpose: the connection is back in the pool before
        # the reranker's model calls start. The pool holds four, and a search that
        # kept one through a few seconds of reranking would starve the others.
        reranked_by = None
        rerank_error = None
        if rerank and hits:
            try:
                order = self.reranker.rerank(query, [hit.text for hit in hits], n)
            except RerankFailed as error:
                hits = hits[:n]
                rerank_error = str(error)
            else:
                hits = [
                    hits[index].model_copy(update={"rerank_score": score})
                    for index, score in order
                ]
                reranked_by = self.reranker.name

            # Candidates that did not make the cut take their documents with them.
            kept = {hit.source_id for hit in hits}
            documents = [document for document in documents if document.source_id in kept]

        return SearchResult(
            sources=documents,
            hits=hits,
            reranked_by=reranked_by,
            rerank_error=rerank_error,
        )

    def list_sources(self) -> list[SourceRow]:
        """List the catalogue.

        Returns:
            Every source, newest first.
        """
        with (
            self._pool.connection() as connection,
            connection.cursor(row_factory=dict_row) as cursor,
        ):
            cursor.execute(
                "SELECT s.*, "
                "  (SELECT count(*) FROM chunks WHERE source_id = s.source_id) "
                "    AS chunk_count "
                "FROM sources s "
                "ORDER BY s.updated_at DESC, s.source_id"
            )
            return [SourceRow.model_validate(row) for row in cursor.fetchall()]

    def get_structure(
        self,
        source_id: str,
        *,
        revision: str | None = None,
    ) -> SourceRow | None:
        """Look up one document, if it is still at the revision asked for.

        ``None`` covers both ways this fails, absent or moved on, because a
        caller cannot act on the difference.

        Args:
            source_id: The source's id.
            revision: The revision the caller holds. None means whichever
                revision is active.

        Returns:
            The source's row, or None if it is absent or has moved on.
        """
        with (
            self._pool.connection() as connection,
            connection.cursor(row_factory=dict_row) as cursor,
        ):
            cursor.execute(
                "SELECT s.*, "
                "  (SELECT count(*) FROM chunks WHERE source_id = s.source_id) "
                "    AS chunk_count "
                "FROM sources s "
                "WHERE s.source_id = %(source_id)s "
                "  AND (%(revision)s::text IS NULL "
                "       OR s.active_revision = %(revision)s)",
                {"source_id": source_id, "revision": revision},
            )
            row = cursor.fetchone()
        return SourceRow.model_validate(row) if row else None

    def ping(self) -> None:
        """Reach the database and come straight back. Raises if it cannot.

        For a readiness probe, instead of :meth:`status`, which counts and
        de-duplicates over every chunk: 25 ms and a sequential scan on the live
        corpus, against 0.6 ms for this.
        """
        with self._pool.connection() as connection:
            connection.execute("SELECT 1")

    def status(self) -> StoreStatus:
        """Readiness, and the one inconsistency worth reporting.

        ``embedding_models`` scans the chunks table, so this is a startup or
        health-check call rather than something to put on a request path.

        Returns:
            The width, the counts and the embedding models in use.
        """
        with self._pool.connection() as connection:
            row = connection.execute(
                "SELECT (SELECT count(*) FROM sources), "
                "       (SELECT count(*) FROM chunks), "
                "       (SELECT coalesce(array_agg(DISTINCT embedding_model), "
                "                        ARRAY[]::text[]) FROM chunks)"
            ).fetchone()
        assert row is not None  # three scalar subqueries always give one row
        return StoreStatus(
            dimension=self._dimension,
            sources=row[0],
            chunks=row[1],
            embedding_models=sorted(row[2]),
        )


# --------------------------------------------------------------------------- #
# The SQL, and the bits of it that are not one-liners
# --------------------------------------------------------------------------- #


def _configure_connection(connection: Connection) -> None:
    """Run once per pooled connection, before anybody borrows it.

    ``iterative_scan`` is the one that would otherwise be a silent bug: with a
    filter applied, HNSW returns fewer than ``k`` rows and says nothing.
    """
    register_vector(connection)
    connection.execute("SET hnsw.iterative_scan = strict_order")
    # The pool's docs are explicit: leave no transaction open here. `SET` without
    # `LOCAL` survives the commit and applies for the connection's whole life.
    connection.commit()


#: What :class:`~juena_rag.store.code.CodeStore` adds to every query it shares
#: with this store: a row counts only if its source is a ``code`` source and the
#: row is at that source's active revision. Constant text, never a parameter.
_ACTIVE_CODE_CHUNK: LiteralString = """
              AND chunks.category = 'code'
              AND EXISTS (SELECT 1 FROM sources s
                          WHERE s.source_id = chunks.source_id
                            AND s.category = 'code'
                            AND s.active_revision = chunks.source_revision)"""


def _definitions_sql(*, code_only: bool = False) -> LiteralString:
    """Exact-name lookup at each source's active revision.

    ``code_only`` also requires the source to be a ``code`` source.
    """
    scope = "AND s.category = 'code'" if code_only else ""
    return f"""SELECT d.source_id, d.source_revision AS revision, d.source_uri,
                      d.language, d.dotted, d.name, d.start_line, d.end_line
               FROM definitions d JOIN sources s ON s.source_id = d.source_id
                   AND s.active_revision = d.source_revision {scope}
               WHERE d.source_id = ANY(%(sources)s)
                 AND (d.dotted = ANY(%(names)s) OR d.name = ANY(%(names)s)
                      OR (d.language = 'fortran'
                          AND (lower(d.dotted) = ANY(%(lowered)s)
                               OR lower(d.name) = ANY(%(lowered)s))))
               ORDER BY array_position(%(names)s::text[], d.dotted) NULLS LAST,
                        array_position(%(names)s::text[], d.name) NULLS LAST,
                        array_position(%(lowered)s::text[], lower(d.dotted))
                            NULLS LAST,
                        array_position(%(lowered)s::text[], lower(d.name))
                            NULLS LAST,
                        d.source_id, d.source_uri, d.start_line, d.end_line, d.dotted
               LIMIT %(limit)s"""


def _search_sql(dimension: int, *, code_only: bool = False) -> str:
    """The two-stage query. ``dimension`` is interpolated for the same reason the DDL's is.

    A cast to ``bit(N)`` is a type, and a type cannot be a query parameter -- so
    the number goes into the text, exactly as it does in ``ddl.sql``.

    ``code_only`` adds :data:`_ACTIVE_CODE_CHUNK` to the candidates' filter, so it
    applies before ranking and limiting, never after.
    """
    scope = _ACTIVE_CODE_CHUNK if code_only else ""
    return f"""
        WITH candidates AS (
            SELECT chunk_id, source_id, source_revision, chunk_index,
                   text, source_uri, language, category, chunk_kind,
                   content_hash, extra, embedding_model, schema_version,
                   embedding <=> %(query)s AS distance
            FROM chunks
            WHERE (%(sources)s::text[] IS NULL OR source_id = ANY(%(sources)s))
              AND (%(categories)s::text[] IS NULL OR category = ANY(%(categories)s))
              AND (%(chunk_kinds)s::text[] IS NULL OR chunk_kind = ANY(%(chunk_kinds)s)){scope}
            -- The indexed expression, applied to the same column with the same
            -- cast. Drop the `::bit(N)` and Postgres plans a sequential scan
            -- without saying so.
            ORDER BY binary_quantize(embedding)::bit({dimension})
                     <~> binary_quantize(%(query)s)::bit({dimension})
            LIMIT %(k)s
        )
        SELECT * FROM candidates ORDER BY distance LIMIT %(n)s
    """


_SOURCE_UPSERT = """
    INSERT INTO sources (source_id, category, title, authors,
                         artifact_uri, artifact_format, artifact_hash, parser)
    VALUES (%(source_id)s, %(category)s, %(title)s, %(authors)s,
            %(artifact_uri)s, %(artifact_format)s, %(artifact_hash)s, %(parser)s)
    ON CONFLICT (source_id) DO UPDATE SET
        category        = EXCLUDED.category,
        title           = EXCLUDED.title,
        authors         = EXCLUDED.authors,
        artifact_uri    = EXCLUDED.artifact_uri,
        artifact_format = EXCLUDED.artifact_format,
        artifact_hash   = EXCLUDED.artifact_hash,
        parser          = EXCLUDED.parser,
        updated_at      = now()
"""


def _upsert_source(connection: Connection, metadata: SourceMetadata) -> None:
    """Write the `sources` row, leaving ``active_revision`` where it is."""
    connection.execute(_SOURCE_UPSERT, source_row(metadata))


def _lock_source(connection: Connection, source_id: str) -> bool:
    """Keep file-level edits from racing a definition backfill for this source."""
    row = connection.execute(
        "SELECT 1 FROM sources WHERE source_id = %s FOR UPDATE", (source_id,)
    ).fetchone()
    return row is not None


def insert_definitions(
    connection: Connection,
    source_id: str,
    revision: str,
    definitions: Sequence[CodeDefinition],
) -> int:
    """Insert a repository's declarations in the caller's transaction.

    Args:
        connection: The current write connection.
        source_id: Repository being indexed.
        revision: Commit the files came from.
        definitions: Parsed declarations for the indexed files.

    Returns:
        Number of distinct rows inserted.
    """
    if not definitions:
        return 0
    with connection.cursor() as cursor:
        cursor.executemany(
            """INSERT INTO definitions
               (source_id, source_revision, source_uri, language, dotted, name, start_line, end_line)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
               ON CONFLICT DO NOTHING""",
            [
                (
                    source_id,
                    revision,
                    item.source_uri,
                    item.language,
                    item.dotted,
                    item.name,
                    item.start_line,
                    item.end_line,
                )
                for item in definitions
            ],
        )
        return cursor.rowcount


def _insert_chunks(
    connection: Connection,
    rows: list[dict[str, Any]],
    *,
    on_conflict_update: bool = False,
) -> None:
    """Insert prepared rows, wrapping the two values psycopg needs told about.

    ``executemany`` rather than the faster ``COPY``: the embedding call ahead of
    this takes minutes and the insert seconds, so ``COPY`` would gain nothing
    measurable.
    """
    if not rows:
        return
    placeholders = ", ".join(f"%({column})s" for column in CHUNK_INSERT_COLUMNS)
    statement = f"INSERT INTO chunks ({', '.join(CHUNK_INSERT_COLUMNS)}) VALUES ({placeholders})"
    if on_conflict_update:
        assignments = ", ".join(
            f"{column} = EXCLUDED.{column}"
            for column in CHUNK_INSERT_COLUMNS
            if column != "chunk_id"
        )
        statement += f" ON CONFLICT (chunk_id) DO UPDATE SET {assignments}"

    adapted = [
        {**row, "extra": Json(row["extra"]), "embedding": Vector(row["embedding"])}
        for row in rows
    ]
    with connection.cursor() as cursor:
        cursor.executemany(statement, adapted)
