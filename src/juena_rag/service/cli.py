"""Serve, import repositories, populate the definition index, or manage API keys.

    juena-rag serve --host 0.0.0.0
    juena-rag ingest-repo sampledb --config repositories.yaml --dry-run
    juena-rag backfill-definitions sampledb --cache-dir data/repos
    juena-rag keys issue --owner anna --name "laptop - Claude Code"

Nothing heavy is imported at the top, so ``juena-rag --help`` still answers on the
base install where neither FastAPI nor psycopg is present. No subcommand
reads a ``.env`` file -- the package never reads files for its settings. From a
clone, ``set -a; source .env; set +a`` exports it first; ``uv run --env-file``
would not expand the ``${POSTGRES_PORT:-5433}`` references that file uses.
"""

import argparse
import re
import sys
from pathlib import Path
from typing import NoReturn

from juena_rag.store.keys import KEY_PREFIX

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000

#: Where clones live, relative to wherever the command runs.
DEFAULT_CACHE_DIR = Path("data/repos")

# A key anywhere in a command line, e.g. one pasted with its `Authorization` header.
_KEY_IN_TEXT = re.compile(re.escape(KEY_PREFIX) + r"\S*")


class _Parser(argparse.ArgumentParser):
    """An argument parser whose error messages never repeat an API key.

    argparse quotes unexpected arguments back, so pasting ``Bearer <key>`` after
    ``keys revoke`` would print the key. Subcommand parsers inherit this class.
    """

    def error(self, message: str) -> NoReturn:
        super().error(_KEY_IN_TEXT.sub(KEY_PREFIX + "[redacted]", message))


def main(argv: list[str] | None = None) -> int:
    """Run the ``juena-rag`` console script.

    Args:
        argv: The command-line arguments. None means ``sys.argv``.

    Returns:
        The process's exit code.
    """
    parser = _Parser(
        prog="juena-rag", description="The JCNS knowledge base: serve it, or fill it."
    )
    subcommands = parser.add_subparsers(dest="command", required=True)

    serve = subcommands.add_parser("serve", help="run the read-only HTTP service")
    serve.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help="which address to listen on. Use 0.0.0.0 in a container, where "
        "nothing outside the pod can reach its loopback (default: %(default)s)",
    )
    serve.add_argument("--port", type=int, default=DEFAULT_PORT)
    serve.add_argument(
        "--log-level",
        default="info",
        choices=("critical", "error", "warning", "info", "debug", "trace"),
    )

    ingest = subcommands.add_parser(
        "ingest-repo",
        help="clone a git repository, chunk it, embed it and store it as one source",
    )
    ingest.add_argument("repository", help="an id from the --config file")
    ingest.add_argument(
        "--config",
        type=Path,
        required=True,
        help="your repositories.yaml: which files to index, and the chunk_size and "
        "chunk_overlap to split them with",
    )
    ingest.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="where clones live (default: %(default)s)",
    )
    ingest.add_argument(
        "--dry-run",
        action="store_true",
        help="chunk and count only -- no embedding, no database",
    )
    ingest.add_argument(
        "--no-sync",
        action="store_true",
        help="use the clone as it stands, without fetching -- for working offline, "
        "or comparing against the exact revision somebody else indexed",
    )
    ingest.add_argument(
        "--force",
        action="store_true",
        help="re-ingest even when the stored revision already matches",
    )
    ingest.add_argument(
        "--limit",
        type=int,
        help="only the first N files, for a cheap smoke test against the real model",
    )

    backfill = subcommands.add_parser(
        "backfill-definitions",
        help="populate definitions from indexed Git commits without embedding",
    )
    backfill.add_argument("repositories", nargs="+", help="indexed repository IDs")
    backfill.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="where the local clones live (default: %(default)s)",
    )

    keys = subcommands.add_parser(
        "keys", help="issue, list and revoke personal API keys for codes-mcp"
    )
    key_commands = keys.add_subparsers(dest="key_command", required=True)
    issue = key_commands.add_parser(
        "issue", help="create a key and print it, the only time it is shown"
    )
    issue.add_argument("--owner", required=True, help="who the key belongs to")
    issue.add_argument(
        "--name", required=True, help='what the owner calls it, e.g. "laptop"'
    )
    issue.add_argument(
        "--days",
        type=_lifetime_days,
        default=90,
        help="days until it expires, 1 to 365 (default: %(default)s)",
    )
    listing = key_commands.add_parser(
        "list", help="show keys, without the keys themselves"
    )
    listing.add_argument("--owner", help="only this owner's keys")
    revoke = key_commands.add_parser("revoke", help="stop a key working at once")
    revoke.add_argument("key_id", help="the id `keys list` shows")

    arguments = parser.parse_args(argv)

    if arguments.command == "keys":
        return _keys(arguments)
    if arguments.command == "backfill-definitions":
        return _backfill(arguments)
    if arguments.command == "ingest-repo":
        return _ingest(arguments)
    return _serve(
        host=arguments.host, port=arguments.port, log_level=arguments.log_level
    )


def _backfill(arguments: argparse.Namespace) -> int:
    """Rebuild the definition index one repository at a time."""
    import os

    try:
        import psycopg

        from juena_rag.ingest.code.definitions import backfill_definitions
    except ImportError as error:
        print(f"Backfill needs juena-rag[store]: {error}", file=sys.stderr)
        return 1
    dsn = os.environ.get("JUENA_RAG_DSN")
    if not dsn:
        print("JUENA_RAG_DSN is not set", file=sys.stderr)
        return 2
    try:
        with psycopg.connect(dsn, autocommit=True) as connection:
            if (
                connection.execute("SELECT to_regclass('definitions')").fetchone()[0]
                is None
            ):
                print("Run migrate_definitions() before backfilling", file=sys.stderr)
                return 2
            for repository in arguments.repositories:
                count = backfill_definitions(
                    connection, repository, arguments.cache_dir
                )
                print(f"{repository}: {count} definitions")
    except (ValueError, OSError, psycopg.Error) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


def _lifetime_days(text: str) -> int:
    """``--days``, checked before a timedelta is built from it."""
    try:
        days = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a whole number of days") from None
    if not 1 <= days <= 365:
        raise argparse.ArgumentTypeError("must be from 1 to 365")
    return days


def _keys(arguments: argparse.Namespace) -> int:
    """Issue, list or revoke API keys, needing nothing but the database."""
    import os
    from datetime import timedelta

    try:
        import psycopg
    except ImportError as error:
        print(f"Managing keys needs juena-rag[store]: {error}", file=sys.stderr)
        return 1
    from juena_rag.store.keys import is_key_id, issue_key, list_keys, revoke_key

    # Checked before connecting, and never echoed: what was pasted here may be a key.
    if arguments.key_command == "revoke" and not is_key_id(arguments.key_id):
        print(
            "That is not a key id. `juena-rag keys list` shows the ids.",
            file=sys.stderr,
        )
        return 2
    dsn = os.environ.get("JUENA_RAG_DSN")
    if not dsn:
        print("JUENA_RAG_DSN is not set", file=sys.stderr)
        return 2
    try:
        with psycopg.connect(dsn, autocommit=True) as connection:
            if (
                connection.execute("SELECT to_regclass('api_keys')").fetchone()[0]
                is None
            ):
                print("Run migrate_api_keys() before managing keys", file=sys.stderr)
                return 2
            if arguments.key_command == "issue":
                issued = issue_key(
                    connection,
                    owner=arguments.owner,
                    name=arguments.name,
                    lifetime=timedelta(days=arguments.days),
                )
                record = issued.record
                print(issued.key)
                print(
                    f"Issued {record.key_id} to {record.owner} ({record.name}), "
                    f"expiring {record.expires_at:%Y-%m-%d}. This is the only time "
                    "the key is shown.",
                    file=sys.stderr,
                )
                return 0
            if arguments.key_command == "list":
                now = connection.execute("SELECT statement_timestamp()").fetchone()[0]
                for record in list_keys(connection, owner=arguments.owner):
                    last_used = (
                        f"{record.last_used_at:%Y-%m-%d}"
                        if record.last_used_at
                        else "-"
                    )
                    print(
                        "\t".join(
                            (
                                record.key_id,
                                record.display + "...",
                                record.owner,
                                record.name,
                                f"{record.created_at:%Y-%m-%d}",
                                f"{record.expires_at:%Y-%m-%d}",
                                last_used,
                                record.status(now),
                            )
                        )
                    )
                return 0
            if revoke_key(connection, arguments.key_id):
                print(f"Revoked {arguments.key_id}", file=sys.stderr)
                return 0
            print(f"No active key {arguments.key_id}", file=sys.stderr)
            return 1
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    except psycopg.Error as error:
        print(error, file=sys.stderr)
        return 1


def _ingest(arguments: argparse.Namespace) -> int:
    """Run one ingest, turning a missing extra or a bad config into a sentence."""
    try:
        from juena_rag.ingest.code.pipeline import ingest_repository
    except ImportError as error:
        print(
            f"ingestion is not installed: {error}\n  pip install 'juena-rag[ingest]'",
            file=sys.stderr,
        )
        return 1

    # A config without chunk_size, or a missing API key, raises with a sentence
    # meant to be read -- print it rather than a traceback.
    try:
        return ingest_repository(
            arguments.repository,
            config_path=arguments.config,
            cache_dir=arguments.cache_dir,
            dry_run=arguments.dry_run,
            no_sync=arguments.no_sync,
            force=arguments.force,
            limit=arguments.limit,
        )
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2


def _serve(*, host: str, port: int, log_level: str) -> int:
    """Check the configuration is real, open the pool, then serve until stopped."""
    try:
        import uvicorn

        from juena_rag.embedding.base import verify_dimension
        from juena_rag.embedding.blablador import BlabladorEmbedder
        from juena_rag.reranking.blablador import BlabladorReranker
        from juena_rag.service.app import create_app
        from juena_rag.service.settings import ServiceSettings
        from juena_rag.store.pgvector import Store
    except ImportError as error:
        print(
            f"the service is not installed: {error}.\n  pip install 'juena-rag[serve]'",
            file=sys.stderr,
        )
        return 1

    # Both of these raise with a sentence meant to be read, so print it rather
    # than a traceback -- a missing environment variable is not a crash.
    try:
        settings = ServiceSettings.from_env()
        embedder = BlabladorEmbedder.from_env()
        reranker = BlabladorReranker.from_env()
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2

    # Two startup checks, far cheaper here than on the first real search:
    # `verify_dimension` asks the model whether the configured width is real, and
    # `Store` then asks the database column. Each catches a mistake the other
    # cannot see, and a pod that fails either cannot serve a search.
    verify_dimension(embedder)
    print(
        f"embedding with {embedder.metadata.model}, "
        f"{embedder.metadata.dimension} numbers a vector",
        flush=True,
    )
    # No check at startup for the reranker: its Blablador alias is experimental
    # and can be down for hours, and a search that asks for reranking falls back
    # to the vector order meanwhile. Refusing to start would lose search entirely.
    print(
        f"reranking with {reranker.name} when a search asks for it, "
        f"{settings.rerank_candidates} candidates",
        flush=True,
    )

    with Store(
        settings.dsn,
        embedder=embedder,
        reranker=reranker,
        rerank_candidates=settings.rerank_candidates,
        min_size=settings.pool_min_size,
        max_size=settings.pool_max_size,
    ) as store:
        print(
            f"{settings.pool_max_size} database connections, "
            f"{settings.max_concurrency} requests at a time",
            flush=True,
        )
        codes_mcp = None
        if settings.repo_dir:
            from juena_rag.service.codes_mcp import EMBED_SECONDS

            # Its own client: a codes-mcp call must not wait out /v1's
            # timeout and retries on a stalled embedding service.
            codes_embedder = BlabladorEmbedder.from_env(
                timeout=EMBED_SECONDS, max_retries=0
            )
            codes_mcp = _codes_mcp(store, settings, codes_embedder)
            if codes_mcp is None:
                return 2
        application = create_app(
            store, max_concurrency=settings.max_concurrency, codes_mcp=codes_mcp
        )
        uvicorn.run(application, host=host, port=port, log_level=log_level)
    return 0


def _codes_mcp(store, settings, embedder):
    """codes-mcp's app, or None after printing why it cannot be served.

    ``embedder`` embeds codes-mcp's questions; see
    :func:`~juena_rag.service.codes_mcp.create_codes_mcp`.
    """
    from functools import partial

    from juena_rag.service.codes_mcp import (
        CALL_SECONDS,
        EMBED_SECONDS,
        PATH,
        CallBudget,
        codes_mcp_app,
        create_codes_mcp,
        log_calls_to_stderr,
    )
    from juena_rag.store.code import CodeStore
    from juena_rag.store.keys import authenticate_in, has_key_table

    clones = Path(settings.repo_dir)
    if not clones.is_dir():
        print(f"JUENA_RAG_REPO_DIR {clones} is not a directory", file=sys.stderr)
        return None
    if not has_key_table(store):
        print(
            "codes-mcp needs the api_keys table: run migrate_api_keys() first",
            file=sys.stderr,
        )
        return None
    descriptions: dict[str, str] = {}
    if settings.repo_config:
        import yaml

        from juena_rag.ingest.code.repository import load_repositories

        try:
            repositories = load_repositories(Path(settings.repo_config))
        # A missing file, bad YAML, or entries of the wrong shape.
        except (
            OSError,
            ValueError,
            LookupError,
            TypeError,
            AttributeError,
            yaml.YAMLError,
        ) as error:
            print(
                f"JUENA_RAG_REPO_CONFIG {settings.repo_config} cannot be read: {error}",
                file=sys.stderr,
            )
            return None
        # `description:` with nothing after it is YAML's null: no description.
        descriptions = {
            repo_id: "" if config.description is None else config.description
            for repo_id, config in repositories.items()
        }
        for repo_id, description in descriptions.items():
            if not isinstance(description, str):
                print(
                    f"JUENA_RAG_REPO_CONFIG {settings.repo_config}: the description "
                    f"of {repo_id!r} is not text",
                    file=sys.stderr,
                )
                return None
    server = create_codes_mcp(
        CodeStore(store),
        clones,
        embedder=embedder,
        check_key=partial(authenticate_in, store),
        budget=CallBudget(settings.mcp_calls_per_minute),
        descriptions=descriptions,
    )
    log_calls_to_stderr()
    hosts = ", ".join(("localhost", *settings.mcp_allowed_hosts))
    print(
        f"codes-mcp at {PATH}, clones in {clones}, "
        f"{settings.mcp_calls_per_minute} calls a minute per key, "
        f"{CALL_SECONDS} s a call, at most {EMBED_SECONDS} of them to embed, "
        f"answering to {hosts}",
        flush=True,
    )
    return codes_mcp_app(
        server,
        allowed_hosts=settings.mcp_allowed_hosts,
        allowed_origins=settings.mcp_allowed_origins,
    )


if __name__ == "__main__":  # pragma: no cover - the console script calls main()
    raise SystemExit(main())
