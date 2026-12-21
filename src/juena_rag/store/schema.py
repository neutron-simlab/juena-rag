"""Creating the tables, and pinning the embedding width into them.

The width has to be decided before a single row exists, because pgvector fixes it
when the column is created -- so it is a required argument here rather than a
default anyone could get wrong quietly. Reads ``ddl.sql``, needs no database to
render it, and imports nothing outside the standard library.
"""

from importlib.resources import files
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - for type checkers only, never at runtime
    from psycopg import Connection

#: pgvector's own ceiling for the ``vector`` type. Nothing here can raise it.
MAX_DIMENSION = 16000

#: Every table the DDL creates, in creation order.
_TABLES = ("sources", "chunks", "definitions", "api_keys")

#: The placeholder in ``ddl.sql``. A plain word rather than ``{}`` so the SQL can
#: keep its own braces -- ``extra jsonb NOT NULL DEFAULT '{}'`` is one of them.
DIMENSION_PLACEHOLDER = "<dim>"


class SchemaError(Exception):
    """Base class, so a caller can catch everything this module raises."""


class SchemaAlreadyApplied(SchemaError):
    """The tables are already there, so nothing was changed."""


class VectorExtensionMissing(SchemaError):
    """The database has no ``vector`` extension, and creating it was not asked for."""


def _definitions_ddl() -> str:
    return (
        files("juena_rag.store").joinpath("definitions.sql").read_text(encoding="utf-8")
    )


def _api_keys_ddl() -> str:
    return files("juena_rag.store").joinpath("api_keys.sql").read_text(encoding="utf-8")


def read_ddl() -> str:
    """Read the complete schema for a new database.

    Read through :mod:`importlib.resources` rather than by path, so it also works
    from an installed wheel where the file is not next to a directory listing.

    Returns:
        The SQL text, placeholder and all.
    """
    base = files("juena_rag.store").joinpath("ddl.sql").read_text(encoding="utf-8")
    return base + "\n" + _definitions_ddl() + "\n" + _api_keys_ddl()


def migrate_definitions(connection: "Connection[Any]") -> None:
    """Add the definition index to an existing corpus without changing its rows.

    Run once before ``backfill-definitions`` on an existing database.

    Args:
        connection: An open connection to the existing RAG schema.

    Raises:
        SchemaAlreadyApplied: The definition table already exists.
        SchemaError: The original schema is incomplete.
    """
    with connection.transaction():
        existing = _existing_tables(connection)
        if "definitions" in existing:
            raise SchemaAlreadyApplied("definitions already exists")
        if not {"sources", "chunks"} <= set(existing):
            raise SchemaError("Expected an existing sources and chunks schema")
        connection.execute("SELECT source_id, active_revision FROM sources LIMIT 0")
        connection.execute(
            "SELECT source_id, source_revision, source_uri FROM chunks LIMIT 0"
        )
        connection.execute(_definitions_ddl())


def migrate_api_keys(connection: "Connection[Any]") -> None:
    """Add the API key table to an existing corpus without changing its rows.

    Run once before issuing keys on a database created before the table existed.
    Independent of :func:`migrate_definitions`: either may run first.

    Args:
        connection: An open connection to the existing RAG schema.

    Raises:
        SchemaAlreadyApplied: The key table already exists.
        SchemaError: The original schema is incomplete.
    """
    with connection.transaction():
        existing = _existing_tables(connection)
        if "api_keys" in existing:
            raise SchemaAlreadyApplied("api_keys already exists")
        if not {"sources", "chunks"} <= set(existing):
            raise SchemaError("Expected an existing sources and chunks schema")
        connection.execute(_api_keys_ddl())


def render_ddl(dimension: int) -> str:
    """Fill the embedding width into the DDL.

    The width is checked to be a plain positive integer before it is substituted,
    which is what makes writing it straight into the SQL safe -- pgvector cannot
    take it as a query parameter.

    Args:
        dimension: The embedding width, from 1 to :data:`MAX_DIMENSION`.

    Returns:
        The SQL, ready to run.

    Raises:
        TypeError: If ``dimension`` is not an int, or is a bool.
        ValueError: If ``dimension`` is outside 1 to :data:`MAX_DIMENSION`.
        SchemaError: If ``ddl.sql`` has no placeholder to fill.
    """
    # `True` passes an `isinstance(..., int)` check in Python and would render
    # `vector(True)`, so booleans are excluded explicitly.
    if not isinstance(dimension, int) or isinstance(dimension, bool):
        raise TypeError(f"`dimension` must be an int, not {type(dimension).__name__}")
    if not 1 <= dimension <= MAX_DIMENSION:
        raise ValueError(
            f"`dimension` is {dimension}, which is outside 1..{MAX_DIMENSION} -- "
            "pgvector's own limit for the `vector` type"
        )

    template = read_ddl()
    if DIMENSION_PLACEHOLDER not in template:
        raise SchemaError(
            f"ddl.sql carries no `{DIMENSION_PLACEHOLDER}` placeholder, so the "
            "embedding width would silently be whatever is written in the file"
        )
    return template.replace(DIMENSION_PLACEHOLDER, str(dimension))


def apply_ddl(
    connection: "Connection[Any]",
    *,
    dimension: int,
    create_extension: bool = False,
) -> None:
    """Create the tables and indexes in one transaction, or change nothing.

    Args:
        connection: An open database connection.
        dimension: The embedding width to fix into the ``embedding`` column.
        create_extension: Run ``CREATE EXTENSION vector`` first. Off by default
            because it needs superuser rights, which an application account on
            a managed cluster will not have -- there, an administrator runs it
            once and this only checks it happened.

    Raises:
        VectorExtensionMissing: If the extension is missing and
            ``create_extension`` is off.
        SchemaAlreadyApplied: If any table already exists.
    """
    with connection.transaction():
        if create_extension:
            connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
        elif not _has_vector_extension(connection):
            raise VectorExtensionMissing(
                "this database has no `vector` extension. A superuser runs "
                "`CREATE EXTENSION vector` once per database; pass "
                "create_extension=True only where this connection has the rights "
                "to do it itself, such as a local test container."
            )

        existing = _existing_tables(connection)
        if existing:
            raise SchemaAlreadyApplied(
                f"{', '.join(existing)} already exist(s), so nothing was changed. "
                "Applying this to a populated database is not a migration -- to "
                "start over, drop the tables first."
            )

        # One `execute` with the whole file: psycopg sends multiple statements in
        # one call as long as none of them carries a parameter, and none does.
        connection.execute(render_ddl(dimension))


def _has_vector_extension(connection: "Connection[Any]") -> bool:
    """Is the pgvector extension installed in this database?"""
    row = connection.execute(
        "SELECT 1 FROM pg_extension WHERE extname = 'vector'"
    ).fetchone()
    return row is not None


def _existing_tables(connection: "Connection[Any]") -> list[str]:
    """Which of our tables are already visible on the search path?"""
    row = connection.execute(
        "SELECT to_regclass('sources'), to_regclass('chunks'), "
        "to_regclass('definitions'), to_regclass('api_keys')"
    ).fetchone()
    assert row is not None
    return [name for name, found in zip(_TABLES, row, strict=True) if found]
