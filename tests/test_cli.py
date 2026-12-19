"""The `juena-rag` command: what each subcommand does before it needs a service.

No network. Only the backfill test uses a throwaway database schema.
`ingest-repo --dry-run` clones a two-file repository built in a temporary
folder, so it runs the real clone, list, chunk and count.
"""

import os
import shutil
import subprocess

import pytest

from juena_rag.service.cli import main

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")

PYTHON_FILE = '''\
def fit(data, model):
    """Fit a model to the data."""
    return model(data)
'''


@pytest.fixture
def upstream(tmp_path):
    """A repository with one Python file and a README, on branch `main`."""
    pytest.importorskip("chonkie", reason="needs the `[ingest]` extra")
    root = tmp_path / "upstream"
    root.mkdir()
    (root / "fit.py").write_text(PYTHON_FILE)
    (root / "README.md").write_text("# Tiny\n\nA repository with one function.\n")

    def git(*arguments):
        subprocess.run(
            ["git", "-C", str(root), *arguments], check=True, capture_output=True
        )

    git("init", "--initial-branch", "main")
    git("add", ".")
    git(
        "-c",
        "user.name=test",
        "-c",
        "user.email=test@example.org",
        "commit",
        "--message",
        "two files",
    )
    return root


def a_config(tmp_path, url, **entry):
    """A `repositories.yaml` with one repository called `tiny`."""
    settings = {"chunk_size": 1500, "chunk_overlap": 200} | entry
    lines = [
        "repositories:",
        "  - id: tiny",
        "    source:",
        f"      url: {url}",
        "      branch: main",
        "    include_globs: ['**/*.py', '**/*.md']",
        *(f"    {key}: {value}" for key, value in settings.items()),
    ]
    path = tmp_path / "repositories.yaml"
    path.write_text("\n".join(lines) + "\n")
    return path


def ingest(*arguments):
    return main(["ingest-repo", *map(str, arguments)])


@needs_git
def test_a_dry_run_clones_chunks_and_counts_without_storing(tmp_path, upstream, capsys):
    config = a_config(tmp_path, upstream)

    code = ingest(
        "tiny", "--config", config, "--cache-dir", tmp_path / "cache", "--dry-run"
    )

    out = capsys.readouterr().out
    assert code == 0
    assert "2 files -> " in out
    assert "1 with a symbol" in out
    assert "dry run -- nothing was embedded or stored" in out
    assert (tmp_path / "cache" / "tiny" / "fit.py").is_file()


@needs_git
def test_no_sync_without_a_clone_is_refused(tmp_path, upstream, capsys):
    config = a_config(tmp_path, upstream)

    code = ingest(
        "tiny",
        "--config",
        config,
        "--cache-dir",
        tmp_path / "cache",
        "--no-sync",
        "--dry-run",
    )

    assert code == 2
    assert "there is no clone" in capsys.readouterr().err


def test_an_id_the_config_does_not_have_is_refused_with_the_ones_it_does(
    tmp_path, capsys
):
    pytest.importorskip("chonkie", reason="needs the `[ingest]` extra")
    config = a_config(tmp_path, "https://example.org/tiny.git")

    code = ingest("other", "--config", config, "--dry-run")

    assert code == 2
    assert "Configured: tiny" in capsys.readouterr().err


def test_a_config_without_a_chunk_size_is_refused_with_a_sentence(tmp_path, capsys):
    pytest.importorskip("chonkie", reason="needs the `[ingest]` extra")
    config = tmp_path / "repositories.yaml"
    config.write_text(
        "repositories:\n"
        "  - id: tiny\n"
        "    source: {url: 'https://example.org/tiny.git'}\n"
        "    chunk_overlap: 200\n"
    )

    code = ingest("tiny", "--config", config, "--dry-run")

    assert code == 2
    assert "sets no chunk_size" in capsys.readouterr().err


def test_serve_without_a_database_is_refused_before_it_starts(monkeypatch, capsys):
    pytest.importorskip("uvicorn", reason="needs the `[serve]` extra")
    monkeypatch.delenv("JUENA_RAG_DSN", raising=False)

    code = main(["serve"])

    assert code == 2
    assert "JUENA_RAG_DSN is not set" in capsys.readouterr().err


def test_backfill_requires_an_explicit_database(monkeypatch, capsys):
    monkeypatch.delenv("JUENA_RAG_DSN", raising=False)
    assert main(["backfill-definitions", "tiny"]) == 2
    assert "JUENA_RAG_DSN is not set" in capsys.readouterr().err


@needs_git
def test_backfill_only_replaces_definitions_at_the_indexed_commit(
    upstream, database, store, monkeypatch, capsys
):
    from psycopg.conninfo import make_conninfo

    from juena_rag import ChunkBatch, CodeChunk, SourceMetadata
    from juena_rag.store import migrate_definitions

    revision = subprocess.check_output(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True
    ).strip()
    store.replace_source(
        ChunkBatch(
            source=SourceMetadata(
                source_id="upstream", category="code", revision=revision
            ),
            chunks=[
                CodeChunk(text=line, language="python", source_uri="fit.py")
                for line in PYTHON_FILE.splitlines()
            ],
        )
    )
    namespace = database.execute("SELECT current_schema()").fetchone()[0]
    dsn = make_conninfo(
        os.environ["JUENA_RAG_TEST_DSN"], options=f"-c search_path={namespace},public"
    )
    monkeypatch.setenv("JUENA_RAG_DSN", dsn)
    monkeypatch.delenv("BLABLADOR_API_KEY", raising=False)
    args = ["backfill-definitions", "upstream", "--cache-dir", str(upstream.parent)]
    database.execute("DROP TABLE definitions")
    database.commit()
    assert main(args) == 2
    assert "migrate_definitions" in capsys.readouterr().err
    migrate_definitions(database)
    database.commit()

    # Neither a modified working copy nor a later commit should affect the index.
    (upstream / "fit.py").write_text("def newer(): pass\n")
    subprocess.run(
        [
            "git",
            "-C",
            str(upstream),
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.org",
            "commit",
            "-am",
            "newer",
        ],
        check=True,
        capture_output=True,
    )
    (upstream / "fit.py").unlink()
    before = database.execute("SELECT * FROM chunks ORDER BY chunk_id").fetchall()
    for _ in range(2):
        assert main(args) == 0
    assert (
        database.execute("SELECT * FROM chunks ORDER BY chunk_id").fetchall() == before
    )
    hits = store.definitions(["fit", "newer"], sources=["upstream"])
    assert [(h.dotted, h.revision, h.start_line) for h in hits] == [
        ("fit", revision, 1)
    ]

    database.execute(
        "UPDATE chunks SET source_uri = 'missing.py' WHERE chunk_index = 0"
    )
    database.commit()
    assert main(args) == 1
    assert "missing.py" in capsys.readouterr().err
    assert store.definitions(["fit"], sources=["upstream"]) == hits
