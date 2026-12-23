"""codes-mcp's reads: the code-only store, and what its four tools return.

The database tests ingest a real git repository through the ingestion code, then
change the clone's folder, so anything read from the folder instead of the
commit shows up. A manual sits in the same database with text closer to the
queries than any code, a definitions row of its own and a clone on disk under
its id; no tool may return any of it.

The tests without a database port juena-chatbot's evidence assertions
(``tests/test_software_workflow.py``) onto the moved code, with a fake store
that returns whatever rows a case needs.
"""

import json
import threading
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from gitrepo import a_commit, git, needs_git, write

from juena_rag import ChunkBatch, CodeChunk, ManualChunk, SourceMetadata
from juena_rag.deadline import Deadline, OutOfTime
from juena_rag.repos import IndexedSource
from juena_rag.repos import evidence as evidence_module
from juena_rag.repos import source as source_module
from juena_rag.repos.evidence import (
    BadArgument,
    query_repo,
    read_file,
    resolve_repo_id,
    search_text,
)
from juena_rag.schema.models import DefinitionHit, SearchHit, SearchResult, SourceRow

pytestmark = needs_git

FILES = {
    "lib.py": "def calculate(q):\n    return q * 2\n",
    "job.py": (
        "from .lib import calculate as run\n"
        "class Job:\n"
        "    def step(self, q):\n"
        "        return run(q)\n"
    ),
    "shadow.py": (
        "from .lib import calculate as run\ndef shadow(run):\n    return run(1)\n"
    ),
    "sphere.c": "double Fq(double q) { return q * q; }\n",
    "kernel.c": (
        "static\ndouble kernel(double radius,\n              double thickness,\n"
        "              double density)\n{ return density; }\n"
    ),
    "example.py": 'def Fq(q):\n    """Example amplitude."""\n    return q\n',
    "model.cpp": "namespace Model {\nint size() { return 3; }\n}\n",
    "integral.f90": (
        "module Maths\ncontains\nsubroutine Integrate()\nend subroutine Integrate\n"
        "end module Maths\n"
    ),
    "docs/guide.md": "# Guide\n\nRun the sphere model from the command line.\n",
    **{
        f"docs/page_{i}.md": f"# Page {i}\n\nRun model {i} with option {i}.\n"
        for i in range(6)
    },
    "long.py": "def long_function(q):\n"
    + "".join(f"    q += {i}\n" for i in range(17))
    + "    return q\n",
    "star.py": (
        "from .lib import calculate as run\n"
        "def star_match(value):\n"
        "    match value:\n"
        "        case [*run]:\n"
        "            return run(value)\n"
    ),
    "rest.py": (
        "from .lib import calculate as run\n"
        "def rest_match(value):\n"
        "    match value:\n"
        "        case {**run}:\n"
        "            return run(value)\n"
    ),
    "pkg/__init__.py": "",
    "pkg/lib.py": "def calc(q):\n    return q\n",
    "pkg/job.py": "from pkg.lib import calc\ndef many(q):\n" + "    calc(q)\n" * 40,
    # Both a module and a package named lib: Python imports the package.
    "cpkg/__init__.py": "",
    "cpkg/lib.py": "def run():\n    return 'module'\n",
    "cpkg/lib/__init__.py": "def run():\n    return 'package'\n",
    "cpkg/task.py": "from .lib import run\n\ndef task():\n    return run()\n",
    # One long line, as in a JSON data file; not ingested (no glob matches it).
    "long_line.json": '{"values": "' + "word " * 2400 + '"}\n',
    **{
        f"models/model_{i}.c": f"double Fq(double q) {{ return {i} * q; }}\n"
        for i in range(6)
    },
}

#: The manual's whole text. Asking for exactly this puts it at distance 0, ahead
#: of every code chunk, in any search that can see it.
SECRET = "SECRET-MANUAL where is the sphere amplitude calculated"


def a_repository(root: Path) -> str:
    """Commit FILES, a link and an oversized file; then dirty the folder."""
    revision = a_commit(root, FILES)
    (root / "link.py").symlink_to("lib.py")
    write(root, {"big.py": "x = 1\n" * 100_000})
    git(root, "add", "--all")
    git(root, "commit", "--message", "link and big")
    revision = git(root, "rev-parse", "HEAD").strip()
    # After the commit: none of this is in the index or may be served.
    write(root, {"lib.py": "def changed():\n    return 'EDITED'\n"})
    write(root, {"untracked.py": "def untracked():\n    return 'UNTRACKED'\n"})
    return revision


@pytest.fixture
def corpus(store, database, tmp_path, monkeypatch):
    """The sample repository ingested as code, beside a manual it must never show."""
    # Ingestion needs the [ingest] extra; the cases without a database do not.
    # chunking.py re-raises a missing package as a plain ImportError.
    pipeline = pytest.importorskip(
        "juena_rag.ingest.code.pipeline", exc_type=ImportError
    )
    repository = pytest.importorskip(
        "juena_rag.ingest.code.repository", exc_type=ImportError
    )
    from juena_rag.store.code import CodeStore

    clones = tmp_path / "clones"
    revision = a_repository(clones / "sample")
    config = repository.RepoConfig(
        id="sample",
        name="Sample",
        chunk_size=400,
        chunk_overlap=50,
        include_globs=["**/*.py", "**/*.c", "**/*.cpp", "**/*.f90", "**/*.md"],
        docs_paths=["docs"],
    )
    chunks, definitions = pipeline.collect(
        config, IndexedSource(clones / "sample", revision), None
    )
    store.replace_source(
        ChunkBatch(
            source=SourceMetadata(
                source_id="sample", category="code", revision=revision, title="Sample"
            ),
            chunks=chunks,
            definitions=definitions,
        )
    )

    store.replace_source(
        ChunkBatch(
            source=SourceMetadata(
                source_id="secret-manual",
                category="manual",
                revision="v3",
                title="Secret Manual",
            ),
            chunks=[ManualChunk(text=SECRET)],
        )
    )
    # The API refuses definitions for a document; a row written another way
    # must still stay invisible.
    database.execute(
        "INSERT INTO definitions (source_id, source_revision, source_uri, language,"
        " dotted, name, start_line, end_line) VALUES ('secret-manual', 'v3',"
        " 'secret.py', 'python', 'calculate', 'calculate', 1, 2)"
    )
    database.commit()
    a_commit(
        clones / "secret-manual",
        {"secret.py": "def calculate(q):\n    return 'SECRET-CLONE'\n"},
    )

    embedded: list[str] = []
    embed_query = store._embedder.embed_query
    monkeypatch.setattr(
        store._embedder,
        "embed_query",
        lambda text: embedded.append(text) or embed_query(text),
    )
    opened: list[str] = []

    def counting_source(root, revision, deadline=None):
        opened.append(str(root))
        return IndexedSource(root, revision, deadline)

    monkeypatch.setattr(evidence_module, "IndexedSource", counting_source)

    return SimpleNamespace(
        store=store,
        code=CodeStore(store),
        clones=clones,
        revision=revision,
        database=database,
        embedded=embedded,
        opened=opened,
    )


def leaked(answer: dict) -> bool:
    text = json.dumps(answer)
    return any(
        secret in text
        for secret in ("SECRET", "secret-manual", "Secret Manual", "secret.py")
    )


# --------------------------------------------------------------------------- #
# The code-only store
# --------------------------------------------------------------------------- #


def test_the_code_store_lists_only_active_code_sources(corpus):
    assert {row.source_id for row in corpus.store.list_sources()} == {
        "sample",
        "secret-manual",
    }

    assert [row.source_id for row in corpus.code.list_sources()] == ["sample"]
    assert corpus.code.get_structure("secret-manual") is None
    assert corpus.code.get_structure("sample").active_revision == corpus.revision
    assert corpus.code.get_structure("sample", revision="v3") is None


def test_the_code_store_never_searches_a_document(corpus):
    # The unrestricted store ranks the manual first, so the scope is what hides it.
    assert corpus.store.search(SECRET).hits[0].source_id == "secret-manual"

    result = corpus.code.search(SECRET, k=20, n=20)

    assert result.hits
    assert {hit.source_id for hit in result.hits} == {"sample"}
    assert [source.source_id for source in result.sources] == ["sample"]
    assert corpus.code.search(SECRET, sources=["secret-manual"]).hits == []

    # A chunk labelled code is still the manual's: its source decides.
    corpus.database.execute(
        "UPDATE chunks SET category = 'code' WHERE source_id = 'secret-manual'"
    )
    corpus.database.commit()
    assert corpus.store.search(SECRET, categories=["code"]).hits[0].source_id == (
        "secret-manual"
    )
    assert {hit.source_id for hit in corpus.code.search(SECRET, k=20, n=20).hits} == {
        "sample"
    }


def test_a_search_that_can_match_nothing_embeds_nothing(corpus):
    assert corpus.code.search("x", sources=[]).hits == []
    assert corpus.code.search("x", categories=["manual"]).hits == []
    assert corpus.embedded == []


def test_the_code_store_finds_no_document_definitions(corpus):
    unscoped = corpus.store.definitions(
        ["calculate"], sources=["sample", "secret-manual"]
    )
    assert {hit.source_id for hit in unscoped} == {"sample", "secret-manual"}

    scoped = corpus.code.definitions(["calculate"], sources=["sample", "secret-manual"])

    assert {hit.source_id for hit in scoped} == {"sample"}


def test_the_code_store_reads_only_the_active_revision(corpus):
    corpus.database.execute(
        "UPDATE sources SET active_revision = %s WHERE source_id = 'sample'",
        ("0" * 40,),
    )
    corpus.database.commit()

    assert corpus.code.search("calculate", k=20, n=20).hits == []
    assert corpus.code.definitions(["calculate"], sources=["sample"]) == []


def test_the_code_store_counts_only_code(corpus):
    status = corpus.code.status()

    assert status.sources == 1
    assert status.chunks == corpus.store.get_structure("sample").chunk_count


def test_the_code_store_cannot_write():
    from juena_rag.store.code import CodeStore

    for write_method in (
        "register_source",
        "replace_source",
        "upsert_chunks",
        "delete_chunks",
        "delete_source",
    ):
        assert not hasattr(CodeStore, write_method)


def test_the_code_store_refuses_reranking(corpus):
    with pytest.raises(ValueError, match="does not rerank"):
        corpus.code.search("x", rerank=True)


# --------------------------------------------------------------------------- #
# Nothing outside the scope reaches a tool
# --------------------------------------------------------------------------- #


def test_a_document_id_answers_exactly_like_an_unknown_one(corpus):
    for intent in evidence_module.INTENTS:
        document = query_repo(
            corpus.code, corpus.clones, "secret-manual", "calculate", intent=intent
        )
        unknown = query_repo(
            corpus.code, corpus.clones, "nothing", "calculate", intent=intent
        )
        assert document == unknown | {"repo_id": "secret-manual"}
        assert document["status"] == "unknown_repo"
        assert document["revision"] is None and document["evidence"] == []

    document = read_file(corpus.code, corpus.clones, "/repos/secret-manual/secret.py")
    unknown = read_file(corpus.code, corpus.clones, "/repos/nothing/secret.py")
    assert document == unknown | {"path": "/repos/secret-manual/secret.py"}
    assert document["status"] == "unknown_repo" and "content" not in document

    # A refusal costs neither an embedding nor any git work.
    assert corpus.embedded == [] and corpus.opened == []


def test_no_tool_returns_the_document(corpus):
    answers = [
        resolve_repo_id(corpus.code),
        resolve_repo_id(corpus.code, query=SECRET, name="Secret Manual"),
        *(
            query_repo(corpus.code, corpus.clones, "sample", SECRET, intent=intent)
            for intent in evidence_module.INTENTS
        ),
        query_repo(
            corpus.code, corpus.clones, "sample", "calculate", symbol="calculate"
        ),
    ]

    assert not any(leaked(answer) for answer in answers)
    assert [repo["repo_id"] for repo in answers[0]["repositories"]] == ["sample"]


# --------------------------------------------------------------------------- #
# Evidence from the commit
# --------------------------------------------------------------------------- #


def test_a_unique_declaration_needs_no_embedding(corpus):
    answer = query_repo(
        corpus.code, corpus.clones, "sample", "Where is it?", symbol="Job.step"
    )

    assert answer["status"] == "ok" and answer["revision"] == corpus.revision
    [record] = answer["evidence"]
    assert (record["path"], record["start_line"], record["end_line"]) == (
        "/repos/sample/job.py",
        3,
        4,
    )
    assert record["checked"] == "declaration" and "def step" in record["excerpt"]
    assert corpus.embedded == []


def test_an_ambiguous_name_puts_the_file_named_in_the_question_first(corpus):
    answer = query_repo(
        corpus.code,
        corpus.clones,
        "sample",
        "Where is the sphere amplitude defined?",
        symbol="Fq",
        intent="definition",
    )

    assert answer["evidence"][0]["path"] == "/repos/sample/sphere.c"
    assert len(answer["evidence"]) > 1
    # Eight files declare Fq and five are read.
    assert answer["truncated"] is True


def test_a_call_is_followed_through_its_import(corpus):
    answer = query_repo(
        corpus.code,
        corpus.clones,
        "sample",
        "What does it call?",
        symbol="Job.step",
        intent="calls",
    )

    record = answer["evidence"][0]
    assert record["checked"] == "call"
    assert (record["caller_path"], record["import_line"], record["call_line"]) == (
        "/repos/sample/job.py",
        1,
        4,
    )
    # The committed callee, not the edit in the clone's folder.
    assert (record["path"], record["symbol"], record["start_line"]) == (
        "/repos/sample/lib.py",
        "calculate",
        1,
    )


def test_a_shadowed_import_is_not_a_call(corpus):
    answer = query_repo(
        corpus.code,
        corpus.clones,
        "sample",
        "What does it call?",
        symbol="shadow",
        intent="calls",
    )

    assert answer["status"] == "empty" and answer["evidence"] == []


def agrees_with_read_file(corpus, answer: dict) -> None:
    """Every excerpt is what read-file shows for its lines, at the same revision."""
    for record in answer["evidence"]:
        assert (
            "EDITED" not in record["excerpt"] and "UNTRACKED" not in record["excerpt"]
        )
        first, last = record["start_line"], record["end_line"]
        lines = read_file(
            corpus.code,
            corpus.clones,
            record["path"],
            offset=first - 1,
            limit=last - first + 1,
            expected_revision=answer["revision"],
        )["content"].split("\n")
        shown = "\n".join(line.split("\t", 1)[1] for line in lines)
        assert shown.startswith(record["excerpt"])


def test_a_question_that_names_nothing_gets_checked_excerpts(corpus):
    answer = query_repo(corpus.code, corpus.clones, "sample", "doubling a value")

    assert answer["status"] == "ok"
    assert {record["checked"] for record in answer["evidence"]} == {"text"}
    agrees_with_read_file(corpus, answer)


def test_declarations_agree_with_read_file(corpus):
    answer = query_repo(
        corpus.code, corpus.clones, "sample", "the sphere amplitude", symbol="Fq"
    )

    assert {record["checked"] for record in answer["evidence"]} == {"declaration"}
    agrees_with_read_file(corpus, answer)


def test_documentation_intent_returns_documentation(corpus):
    answer = query_repo(
        corpus.code, corpus.clones, "sample", "run the model", intent="documentation"
    )

    # Seven documentation files match; five are returned, and the answer says so.
    assert len(answer["evidence"]) == 5 and answer["truncated"] is True
    for record in answer["evidence"]:
        assert record["is_doc"] is True and record["truncated"] is False
        assert record["path"].startswith("/repos/sample/docs/")
        assert "symbol" not in record
    agrees_with_read_file(corpus, answer)


def test_an_indexed_text_that_is_not_in_the_commit_is_never_returned(
    corpus, monkeypatch
):
    """lib.py's chunk is made documentation, and every checked excerpt is returned."""
    monkeypatch.setattr(evidence_module, "EXCERPTS", 50)

    def lib_excerpts():
        answer = query_repo(
            corpus.code,
            corpus.clones,
            "sample",
            FILES["lib.py"],
            intent="documentation",
        )
        assert "TAMPERED" not in json.dumps(answer)
        return [r for r in answer["evidence"] if r["path"] == "/repos/sample/lib.py"]

    corpus.database.execute(
        "UPDATE chunks SET extra = extra || '{\"is_doc\": true}'"
        " WHERE source_id = 'sample' AND source_uri = 'lib.py'"
    )
    corpus.database.commit()
    assert len(lib_excerpts()) == 1

    corpus.database.execute(
        "UPDATE chunks SET text = %s WHERE source_id = 'sample' AND source_uri = 'lib.py'",
        ("def calculate(q):\n    return 'TAMPERED'\n",),
    )
    corpus.database.commit()
    assert lib_excerpts() == []


def test_a_moved_index_answers_retry(corpus):
    from juena_rag.store.code import CodeStore

    class Moving(CodeStore):
        """The index moves on right after the first lookup."""

        def get_structure(self, source_id, *, revision=None):
            if revision is not None:
                return None
            return super().get_structure(source_id)

    answer = query_repo(Moving(corpus.store), corpus.clones, "sample", "calculate")

    assert answer["status"] == "retry" and answer["evidence"] == []


def test_a_commit_the_clone_lacks_answers_missing_commit(corpus, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()

    answer = query_repo(corpus.code, empty, "sample", "calculate")
    read = read_file(corpus.code, empty, "/repos/sample/lib.py")

    assert (answer["status"], answer["revision"]) == ("missing_commit", corpus.revision)
    assert (read["status"], read["revision"]) == ("missing_commit", corpus.revision)


# --------------------------------------------------------------------------- #
# read-file
# --------------------------------------------------------------------------- #


def test_read_file_numbers_the_committed_lines(corpus):
    answer = read_file(
        corpus.code, corpus.clones, "/repos/sample/job.py", offset=2, limit=2
    )

    assert answer["status"] == "ok" and answer["revision"] == corpus.revision
    assert (answer["start_line"], answer["end_line"], answer["total_lines"]) == (
        3,
        4,
        4,
    )
    assert (
        answer["content"]
        == "     3\t    def step(self, q):\n     4\t        return run(q)"
    )
    assert answer["truncated"] is False

    committed = read_file(corpus.code, corpus.clones, "/repos/sample/lib.py")
    assert "calculate" in committed["content"] and "EDITED" not in committed["content"]


@pytest.mark.parametrize(
    "path,status",
    [
        ("/repos/sample/untracked.py", "not_found"),
        ("/repos/sample/link.py", "not_found"),
        ("/repos/sample/../secret-manual/secret.py", "not_found"),
        ("/repos/sample/docs", "not_found"),
        ("/repos/sample/", "not_found"),
        ("sample/lib.py", "not_found"),
        ("/repos/sample/big.py", "too_large"),
    ],
)
def test_read_file_serves_only_ordinary_committed_files(corpus, path, status):
    answer = read_file(corpus.code, corpus.clones, path)

    assert answer["status"] == status and "content" not in answer
    # `path` is the caller's own argument, echoed back.
    assert not leaked({key: value for key, value in answer.items() if key != "path"})


def test_read_file_refuses_another_revision(corpus):
    answer = read_file(
        corpus.code, corpus.clones, "/repos/sample/lib.py", expected_revision="0" * 40
    )

    assert (answer["status"], answer["revision"]) == ("retry", corpus.revision)
    assert "content" not in answer


def test_read_file_reports_what_its_limits_cut(corpus, tmp_path, monkeypatch):
    monkeypatch.setattr(evidence_module, "MAX_LINES", 2)
    monkeypatch.setattr(evidence_module, "MAX_LINE_CHARS", 10)

    answer = read_file(corpus.code, corpus.clones, "/repos/sample/job.py", limit=50)

    assert (answer["start_line"], answer["end_line"]) == (1, 2)
    assert answer["truncated"] is True
    assert all(
        len(line.split("\t", 1)[1]) <= 10 for line in answer["content"].split("\n")
    )


def test_read_file_rejects_a_negative_range(corpus):
    with pytest.raises(ValueError):
        read_file(corpus.code, corpus.clones, "/repos/sample/lib.py", offset=-1)
    with pytest.raises(ValueError):
        read_file(corpus.code, corpus.clones, "/repos/sample/lib.py", limit=0)


# --------------------------------------------------------------------------- #
# resolve-repo-id
# --------------------------------------------------------------------------- #


def test_resolve_puts_an_exact_name_first_and_lists_the_rest(corpus):
    store = corpus.store
    store.replace_source(
        ChunkBatch(
            source=SourceMetadata(source_id="other", category="code", revision="r1"),
            chunks=[CodeChunk(text="x = 1", source_uri="x.py", language="python")],
        )
    )

    answer = resolve_repo_id(
        corpus.code,
        name="SAMPLE",
        descriptions={"sample": "A sample repository.", "secret-manual": "secret"},
    )

    assert [repo["repo_id"] for repo in answer["repositories"]] == ["sample", "other"]
    assert answer["repositories"][0] == {
        "repo_id": "sample",
        "title": "Sample",
        "description": "A sample repository.",
    }
    assert answer["truncated"] is False and not leaked(answer)


# --------------------------------------------------------------------------- #
# search-text
# --------------------------------------------------------------------------- #


def test_search_text_is_scoped_like_the_other_tools(corpus):
    """A document's id is unknown, its clone is never opened, and nothing embeds."""
    hidden = search_text(corpus.code, corpus.clones, "secret-manual", "SECRET")
    unknown = search_text(corpus.code, corpus.clones, "nothing", "SECRET")
    found = search_text(corpus.code, corpus.clones, "sample", "SECRET")

    assert hidden == unknown | {"repo_id": "secret-manual"}
    assert hidden["status"] == "unknown_repo" and hidden["matches"] == []
    assert found["status"] == "empty" and found["revision"] == corpus.revision
    assert not leaked(found)
    assert all("secret-manual" not in root for root in corpus.opened)
    assert corpus.embedded == []


def test_search_text_answers_retry_when_the_index_moves(corpus):
    from juena_rag.store.code import CodeStore

    class Moving(CodeStore):
        def get_structure(self, source_id, *, revision=None):
            if revision is not None:
                return None
            return super().get_structure(source_id)

    answer = search_text(Moving(corpus.store), corpus.clones, "sample", "calculate")

    assert answer["status"] == "retry" and answer["matches"] == []


def lines_of(clones, revision, path):
    text = IndexedSource(clones / "sample", revision).read(path)
    assert text is not None
    return text.removesuffix("\n").split("\n")


def test_search_text_finds_committed_lines_as_read_file_numbers_them(clone):
    clones, revision = clone

    answer = search_text(FakeStore(revision), clones, "sample", "return run(")

    assert answer["status"] == "ok" and answer["revision"] == revision
    assert answer["truncated"] is False
    assert [(m["path"], m["start_line"]) for m in answer["matches"]] == [
        ("/repos/sample/cpkg/task.py", 4),
        ("/repos/sample/job.py", 4),
        ("/repos/sample/rest.py", 5),
        ("/repos/sample/shadow.py", 3),
        ("/repos/sample/star.py", 5),
    ]
    for match in answer["matches"]:
        path = match["path"].removeprefix("/repos/sample/")
        line = lines_of(clones, revision, path)[match["start_line"] - 1]
        assert match["excerpt"] == line and match["end_line"] == match["start_line"]
        column = match["column"] - 1
        assert line[column : column + len("return run(")] == "return run("
        assert match["truncated"] is False
        shown = read_file(
            FakeStore(revision),
            clones,
            match["path"],
            offset=match["start_line"] - 1,
            limit=1,
            expected_revision=answer["revision"],
        )
        assert shown["content"].split("\t", 1)[1] == match["excerpt"]


@pytest.mark.parametrize(
    "text,listed",
    [
        ("lib.py", None),  # only the link's target: a link is never listed
        ("x = 1", "big.py"),  # only in big.py, over the 512 KiB read-file serves
        ("EDITED", None),  # only in the folder's edited lib.py
        ("UNTRACKED", None),  # only in an untracked file
    ],
)
def test_a_file_read_file_refuses_contributes_neither_name_nor_line(
    clone, text, listed
):
    clones, revision = clone
    source = IndexedSource(clones / "sample", revision)
    # big.py is in the commit and holds the text: only the size rule keeps it out.
    assert [e.path for e in source.grep(text, source.files())] == (
        [listed] if listed else []
    )

    answer = search_text(FakeStore(revision), clones, "sample", text)

    assert answer["status"] == "empty" and answer["matches"] == []
    serialised = json.dumps(answer)
    for refused in ("link.py", "big.py", "untracked.py", "EDITED", "UNTRACKED"):
        assert refused not in serialised


def test_the_committed_text_is_found_where_the_folder_differs(clone):
    clones, revision = clone

    answer = search_text(FakeStore(revision), clones, "sample", "def calculate(q):")

    assert [(m["path"], m["start_line"]) for m in answer["matches"]] == [
        ("/repos/sample/lib.py", 1)
    ]


def test_search_text_caps_matches_per_file_and_in_all(clone, monkeypatch):
    clones, revision = clone

    per_file = search_text(FakeStore(revision), clones, "sample", "calc(q)")
    monkeypatch.setattr(evidence_module, "MAX_MATCHES", 3)
    in_all = search_text(FakeStore(revision), clones, "sample", "double Fq(")

    # pkg/job.py has 40 matching lines; five are shown, then pkg/lib.py's one.
    assert [(m["path"], m["start_line"]) for m in per_file["matches"]] == [
        *(("/repos/sample/pkg/job.py", n) for n in range(3, 8)),
        ("/repos/sample/pkg/lib.py", 1),
    ]
    assert per_file["truncated"] is True
    assert len(in_all["matches"]) == 3 and in_all["truncated"] is True


def test_narrowing_to_one_file_shows_more_than_the_per_file_cap(clone, monkeypatch):
    clones, revision = clone

    whole = search_text(
        FakeStore(revision), clones, "sample", "calc(q)", path_glob="pkg/job.py"
    )
    monkeypatch.setattr(evidence_module, "MAX_MATCHES", 10)
    capped = search_text(
        FakeStore(revision), clones, "sample", "calc(q)", path_glob="pkg/job.py"
    )

    # All 40 lines; with a lower cap in all, that cap, and the cut reported.
    assert [m["start_line"] for m in whole["matches"]] == list(range(3, 43))
    assert whole["truncated"] is False
    assert len(capped["matches"]) == 10 and capped["truncated"] is True


def test_search_text_reports_no_cut_when_everything_fits(clone, monkeypatch):
    clones, revision = clone
    monkeypatch.setattr(evidence_module, "MAX_MATCHES", 1)

    answer = search_text(FakeStore(revision), clones, "sample", "namespace Model")

    assert len(answer["matches"]) == 1 and answer["truncated"] is False


def test_path_glob_narrows_the_files(clone):
    clones, revision = clone

    def paths(glob):
        answer = search_text(
            FakeStore(revision), clones, "sample", "Fq(", path_glob=glob
        )
        return {m["path"].removeprefix("/repos/sample/") for m in answer["matches"]}

    assert paths("*.py") == {"example.py"}
    assert paths("models/*") == {f"models/model_{i}.c" for i in range(5)} | {
        "models/model_5.c"
    }
    assert paths("sphere.c") == {"sphere.c"}
    assert paths("nowhere/*") == set()


def test_a_long_line_shows_a_window_around_its_match(clone):
    clones, revision = clone
    text = '"}'

    answer = search_text(FakeStore(revision), clones, "sample", text)

    (match,) = answer["matches"]
    line = lines_of(clones, revision, "long_line.json")[0]
    assert match["path"] == "/repos/sample/long_line.json" and len(line) > 10_000
    assert match["truncated"] is True and answer["truncated"] is False
    assert len(match["excerpt"]) == evidence_module.MAX_MATCH_CHARS
    assert match["excerpt"] in line and text in match["excerpt"]
    column = match["column"] - 1
    assert line[column : column + len(text)] == text


@pytest.mark.parametrize(
    "text",
    [
        "calculate",  # also in readable files
        "def calculate(q):",  # only in the missing one: git skips it and answers 0
    ],
)
def test_a_missing_file_object_makes_search_text_answer_missing_commit(clone, text):
    clones, revision = clone
    root = clones / "sample"
    blob = git(root, "rev-parse", f"{revision}:lib.py").strip()
    (root / ".git" / "objects" / blob[:2] / blob[2:]).unlink()

    answer = search_text(FakeStore(revision), clones, "sample", text)

    assert answer["status"] == "missing_commit" and answer["matches"] == []
    assert str(clones) not in json.dumps(answer)


@pytest.mark.parametrize(
    "text,glob",
    [
        ("", ""),
        ("   ", ""),
        ("two\nlines", ""),
        ("tab\there", ""),
        ("x" * 201, ""),
        ("replacement \ufffd", ""),
        ("calculate", "*" * 201),
        ("calculate", "bad\nglob"),
    ],
)
def test_a_malformed_search_is_refused(clone, text, glob):
    clones, revision = clone

    with pytest.raises(BadArgument):
        search_text(FakeStore(revision), clones, "sample", text, path_glob=glob)


def found_paths(answer: dict) -> list[str]:
    return [m["path"].removeprefix("/repos/sample/") for m in answer["matches"]]


def attribute_repository(root: Path) -> str:
    """Two text files and one holding a NUL; committed attributes call it binary."""
    return a_commit(
        root,
        {
            ".gitattributes": "*.bin -diff\n",
            "plain.py": "needle = 1\n",
            "marked.py": "needle = 2\n",
            "data.bin": "needle\x00 inside\n",
        },
    )


@pytest.mark.parametrize(
    "where,attributes",
    [
        # Uncommitted: the folder's own attributes file.
        (".gitattributes", "*.bin diff\n*.py -diff\n"),
        # The clone's local attributes, never in any commit.
        (".git/info/attributes", "*.py binary\n*.bin diff\n"),
        # An invalid line: git warns on stderr while it decides what is binary.
        (".gitattributes", "!*.py -diff\n"),
    ],
)
def test_attributes_outside_the_commit_do_not_change_a_search(
    tmp_path, where, attributes
):
    clones = tmp_path / "clones"
    revision = attribute_repository(clones / "sample")
    before = search_text(FakeStore(revision), clones, "sample", "needle")
    (clones / "sample" / where).write_text(attributes)

    after = search_text(FakeStore(revision), clones, "sample", "needle")

    assert found_paths(before) == found_paths(after) == ["marked.py", "plain.py"]
    assert after == before
    assert "\x00" not in json.dumps(after) and "\\u0000" not in json.dumps(after)


def test_a_later_checkout_does_not_change_a_search(tmp_path):
    clones = tmp_path / "clones"
    root = clones / "sample"
    revision = attribute_repository(root)
    before = search_text(FakeStore(revision), clones, "sample", "needle")
    write(root, {".gitattributes": "*.bin diff\n*.py -diff\n"})
    git(root, "commit", "--all", "--message", "attributes changed")

    after = search_text(FakeStore(revision), clones, "sample", "needle")

    assert git(root, "rev-parse", "HEAD").strip() != revision
    assert after == before and found_paths(after) == ["marked.py", "plain.py"]


def a_long_path_repository(
    root: Path,
    kept_text: str = "needle\n" * 7,
    refused_text: str = "needle REFUSED-TEXT\n",
) -> tuple[str, str, str]:
    """A commit with a path whose public form is 1,024 characters, and one of 1,025.

    Made with git's plumbing: no file system takes such paths in a folder.
    """
    a_commit(root, {"short.py": "nothing here\n"})
    base = ("d" * 200 + "/") * 5
    prefix = len("/repos/sample/")
    kept = base + "k" * (1024 - prefix - len(base))
    refused = base + "r" * (1025 - prefix - len(base))
    contents = {kept: kept_text, refused: refused_text}
    for path, text in contents.items():
        blob = root / "blob.tmp"
        blob.write_text(text)
        object_id = git(root, "hash-object", "-w", str(blob)).strip()
        git(root, "update-index", "--add", "--cacheinfo", f"100644,{object_id},{path}")
        blob.unlink()
    git(root, "commit", "--message", "long paths")
    return git(root, "rev-parse", "HEAD").strip(), kept, refused


def test_a_path_read_file_would_refuse_is_never_shown(tmp_path):
    clones = tmp_path / "clones"
    revision, kept, refused = a_long_path_repository(clones / "sample")

    answer = search_text(FakeStore(revision), clones, "sample", "needle")

    assert len(f"/repos/sample/{kept}") == 1024 == evidence_module.MAX_PATH_CHARS
    assert len(f"/repos/sample/{refused}") == 1025
    # The refused file does not count as a second file: all seven lines show.
    assert found_paths(answer) == [kept] * 7 and answer["truncated"] is False
    serialised = json.dumps(answer)
    assert refused not in serialised and "REFUSED-TEXT" not in serialised
    shown = read_file(FakeStore(revision), clones, f"/repos/sample/{kept}")
    assert shown["status"] == "ok"


def test_query_repo_never_shows_a_path_read_file_would_refuse(tmp_path):
    clones = tmp_path / "clones"
    revision, kept, refused = a_long_path_repository(
        clones / "sample",
        kept_text="def calculate(q):\n    return q\n",
        refused_text="def calculate(q):\n    return 'REFUSED-TEXT'\n",
    )
    store = FakeStore(
        revision,
        definitions=[
            a_row(revision, source_uri=kept),
            a_row(revision, source_uri=refused),
        ],
    )

    answer = query_repo(
        store,
        clones,
        "sample",
        "Where is calculate defined?",
        symbol="calculate",
        intent="definition",
    )

    assert answer["status"] == "ok"
    assert [record["path"] for record in answer["evidence"]] == [
        f"/repos/sample/{kept}"
    ]
    serialised = json.dumps(answer)
    assert refused not in serialised and "REFUSED-TEXT" not in serialised


def test_evidence_is_left_out_when_either_of_its_paths_is_too_long(clone, monkeypatch):
    clones, revision = clone
    fits = "/repos/sample/" + "f" * (1024 - len("/repos/sample/"))
    too_long = fits + "x"
    records = [
        {"kind": "call", "path": "/repos/sample/lib.py", "caller_path": fits},
        {"kind": "declaration", "path": too_long},
        {"kind": "call", "path": "/repos/sample/lib.py", "caller_path": too_long},
        {"kind": "excerpt", "path": fits},
    ]

    def gathered(found):
        monkeypatch.setattr(
            evidence_module, "_gather", lambda request, symbol, intent: (found, False)
        )
        return query_repo(FakeStore(revision), clones, "sample", "anything")

    answer = gathered(records)
    none_left = gathered(records[1:3])

    assert answer["evidence"] == [records[0], records[3]]
    assert answer["status"] == "ok" and answer["truncated"] is False
    assert none_left["status"] == "empty" and none_left["evidence"] == []


def test_text_that_looks_like_an_option_is_still_literal(clone):
    clones, revision = clone

    answer = search_text(FakeStore(revision), clones, "sample", "--version")

    assert answer["status"] == "empty"


# --------------------------------------------------------------------------- #
# The chatbot's evidence assertions, on the moved code
# --------------------------------------------------------------------------- #


class FakeStore:
    """Whatever definitions rows and search hits a case needs, for one repository."""

    def __init__(self, revision, definitions=(), search=()):
        self.revision = revision
        self.rows = list(definitions)
        self.paths = list(search)
        self.names: list[list[str]] = []
        self.searches = 0

    def get_structure(self, source_id, *, revision=None):
        if source_id != "sample" or revision not in (None, self.revision):
            return None
        return self.row()

    def row(self):
        return SourceRow(
            source_id="sample",
            category="code",
            active_revision=self.revision,
            updated_at=datetime(2026, 12, 21, tzinfo=UTC),
        )

    def list_sources(self):
        return [self.row()]

    def status(self):
        raise NotImplementedError

    def ping(self):
        pass

    def definitions(self, names, *, sources, limit=50):
        assert sources == ["sample"]
        self.names.append(list(names))
        return list(self.rows)[:limit]

    def search(self, query, **_):
        self.searches += 1
        return SearchResult(hits=[a_hit(path, self.revision) for path in self.paths])


def a_hit(path, revision, language=None):
    return SearchHit(
        chunk_id=f"c-{path}",
        source_id="sample",
        source_revision=revision,
        chunk_index=0,
        text="",
        source_uri=path,
        language=language,
        category="code",
        chunk_kind="code_block",
        content_hash="0" * 64,
        embedding_model="fake",
        schema_version=1,
        distance=0.1,
    )


def a_row(revision, **fields):
    defaults = {
        "source_id": "sample",
        "revision": revision,
        "source_uri": "lib.py",
        "language": "python",
        "dotted": "calculate",
        "name": "calculate",
        "start_line": 1,
        "end_line": 2,
    }
    return DefinitionHit(**(defaults | fields))


@pytest.fixture
def clone(tmp_path):
    clones = tmp_path / "clones"
    return clones, a_repository(clones / "sample")


@pytest.mark.parametrize(
    "language,path,symbol,first,last",
    [
        ("python", "job.py", "Job.step", 3, 4),
        ("c", "sphere.c", "Fq", 1, 1),
        ("c", "kernel.c", "kernel", 1, 5),
        ("cpp", "model.cpp", "Model.size", 2, 2),
        ("fortran", "integral.f90", "Maths.Integrate", 3, 5),
    ],
)
def test_an_exact_declaration_needs_no_search(
    clone, language, path, symbol, first, last
):
    clones, revision = clone
    row = a_row(
        revision,
        source_uri=path,
        language=language,
        dotted=symbol,
        name=symbol.split(".")[-1],
        start_line=first,
        end_line=last,
    )
    store = FakeStore(revision, definitions=[row])

    answer = query_repo(
        store, clones, "sample", "Where is this declared?", symbol=symbol
    )

    assert store.names == [[symbol]] and store.searches == 0
    [record] = answer["evidence"]
    assert record["path"] == f"/repos/sample/{path}"
    assert (record["symbol"], record["language"]) == (symbol, language)
    assert (record["start_line"], record["end_line"]) == (first, last)
    assert row.name in record["excerpt"]
    if symbol == "kernel":
        assert "double density)" in record["excerpt"]


def test_a_cpp_scope_can_be_spelled_as_in_the_source(clone):
    clones, revision = clone
    row = a_row(
        revision,
        source_uri="model.cpp",
        language="cpp",
        dotted="Model.size",
        name="size",
        start_line=2,
        end_line=2,
    )
    store = FakeStore(revision, definitions=[row])

    answer = query_repo(store, clones, "sample", "Model::size")

    assert store.names == [["Model::size", "Model.size"]] and store.searches == 0
    assert answer["evidence"][0]["symbol"] == "Model.size"


@pytest.mark.parametrize(
    "change",
    [
        {"start_line": 2},
        {"end_line": 1},
        {"dotted": "other"},
        {"source_uri": "link.py"},
        {"source_uri": "../lib.py"},
    ],
)
def test_an_unconfirmed_row_is_never_evidence_by_itself(clone, change):
    clones, revision = clone
    store = FakeStore(
        revision, definitions=[a_row(revision, **change)], search=["lib.py"]
    )

    answer = query_repo(store, clones, "sample", "calculate")

    # The search ran, and the record is what the committed file declares.
    assert store.searches == 1
    [record] = answer["evidence"]
    assert (record["path"], record["start_line"], record["end_line"]) == (
        "/repos/sample/lib.py",
        1,
        2,
    )


def test_a_row_from_another_revision_answers_retry(clone):
    clones, revision = clone
    store = FakeStore(revision, definitions=[a_row("b" * 40)])

    assert query_repo(store, clones, "sample", "calculate")["status"] == "retry"


def test_a_search_hit_from_another_revision_answers_retry(clone):
    clones, revision = clone
    store = FakeStore(revision, search=["lib.py"])
    store.search = lambda query, **_: SearchResult(hits=[a_hit("lib.py", "b" * 40)])

    assert query_repo(store, clones, "sample", "doubling")["status"] == "retry"


def test_one_semantic_result_is_never_an_exact_lookup(clone):
    clones, revision = clone
    store = FakeStore(revision, search=["integral.f90"])
    store.search = lambda query, **_: SearchResult(
        hits=[a_hit("integral.f90", revision, language="fortran")]
    )

    answer = query_repo(
        store,
        clones,
        "sample",
        "Locate the integration routine",
        symbol="maths.integrate",
    )

    assert answer["evidence"][0]["symbol"] == "Maths.Integrate"


def test_names_in_the_question_find_their_files_when_search_misses_them(clone):
    clones, revision = clone
    rows = {
        "Job.step": a_row(
            revision,
            source_uri="job.py",
            dotted="Job.step",
            name="step",
            start_line=3,
            end_line=4,
        ),
        "calculate": a_row(revision),
    }
    store = FakeStore(revision, search=["data.txt"])
    store.definitions = lambda names, *, sources, limit=50: [
        rows[name] for name in names if name in rows
    ]

    call = query_repo(store, clones, "sample", "Job.step", intent="calls")
    method = query_repo(store, clones, "sample", "Job.step")
    function = query_repo(store, clones, "sample", "calculate")

    assert (call["evidence"][0]["caller_path"], call["evidence"][0]["symbol"]) == (
        "/repos/sample/job.py",
        "calculate",
    )
    assert (method["evidence"][0]["symbol"], method["evidence"][0]["start_line"]) == (
        "Job.step",
        3,
    )
    assert function["evidence"][0]["path"] == "/repos/sample/lib.py"


def test_a_caller_without_a_verified_call_finds_nothing(clone):
    clones, revision = clone
    row = a_row(
        revision,
        source_uri="shadow.py",
        dotted="shadow",
        name="shadow",
        start_line=2,
        end_line=3,
    )
    store = FakeStore(revision, definitions=[row], search=["job.py"])

    answer = query_repo(
        store, clones, "sample", "What does it call?", symbol="shadow", intent="calls"
    )

    assert answer["status"] == "empty" and store.searches == 1


def test_paths_outside_the_repository_give_no_evidence(clone):
    clones, revision = clone
    store = FakeStore(revision, search=["../lib.py", "/lib.py", "link.py"])

    answer = query_repo(store, clones, "sample", "doubling", intent="definition")

    assert answer["status"] == "empty"


def test_a_malformed_argument_is_refused(clone):
    clones, revision = clone
    store = FakeStore(revision)

    with pytest.raises(ValueError, match="intent"):
        query_repo(store, clones, "sample", "x", intent="grep")
    with pytest.raises(ValueError, match="query"):
        query_repo(store, clones, "sample", "   ")
    with pytest.raises(ValueError, match="symbol"):
        query_repo(store, clones, "sample", "x", symbol="not a name")


# --------------------------------------------------------------------------- #
# Regressions from the step 3 review
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "tamper",
    [
        "jsonb_set(extra, '{start_line}', to_jsonb((extra->>'start_line')::int + 1))",
        "jsonb_set(extra, '{end_index}', to_jsonb((extra->>'end_index')::int + 100))",
        # A negative offset slices the same text in Python: only the bounds stop it.
        (
            "jsonb_set(extra, '{start_index}',"
            " to_jsonb((extra->>'start_index')::int - (extra->>'end_index')::int))"
        ),
    ],
)
def test_an_excerpt_whose_lines_disagree_with_its_offsets_is_dropped(
    corpus, tamper, monkeypatch
):
    monkeypatch.setattr(evidence_module, "EXCERPTS", 50)

    def guide():
        answer = query_repo(
            corpus.code,
            corpus.clones,
            "sample",
            FILES["docs/guide.md"],
            intent="documentation",
        )
        assert "ONLY_IN_INDEX" not in json.dumps(answer)
        return [r for r in answer["evidence"] if r["path"].endswith("/guide.md")]

    corpus.database.execute(
        "UPDATE chunks SET language = 'ONLY_IN_INDEX',"
        " extra = jsonb_set(extra, '{symbol}', '\"ONLY_IN_INDEX\"')"
        " WHERE source_id = 'sample' AND source_uri = 'docs/guide.md'"
    )
    corpus.database.commit()
    # The text and offsets are right: the record stands, without the index's
    # symbol and language.
    assert len(guide()) == 1

    corpus.database.execute(
        f"UPDATE chunks SET extra = {tamper}"
        " WHERE source_id = 'sample' AND source_uri = 'docs/guide.md'"
    )
    corpus.database.commit()
    assert guide() == []


def test_read_file_answers_retry_when_the_index_moves_while_reading(corpus):
    from juena_rag.store.code import CodeStore

    class Moving(CodeStore):
        def get_structure(self, source_id, *, revision=None):
            if revision is not None:
                return None
            return super().get_structure(source_id)

    answer = read_file(Moving(corpus.store), corpus.clones, "/repos/sample/lib.py")

    assert answer["status"] == "retry" and "content" not in answer


def test_search_metadata_is_for_the_hits_revision(corpus, monkeypatch):
    """The source moves between the candidates and their metadata."""
    import psycopg

    execute = psycopg.Cursor.execute
    moved = []

    def racing(self, query, params=None, **kwargs):
        result = execute(self, query, params, **kwargs)
        if "WITH candidates" in str(query) and not moved:
            moved.append(True)
            corpus.database.execute(
                "UPDATE sources SET active_revision = %s WHERE source_id = 'sample'",
                ("1" * 40,),
            )
            corpus.database.commit()
        return result

    monkeypatch.setattr(psycopg.Cursor, "execute", racing)

    result = corpus.code.search("calculate", k=20, n=20)

    assert moved
    assert result.hits == [] and result.sources == []


def test_a_missing_file_object_answers_missing_commit(corpus):
    root = corpus.clones / "sample"
    blob = git(root, "rev-parse", f"{corpus.revision}:lib.py").strip()
    (root / ".git" / "objects" / blob[:2] / blob[2:]).unlink()

    answers = [
        query_repo(
            corpus.code, corpus.clones, "sample", "calculate", symbol="calculate"
        ),
        read_file(corpus.code, corpus.clones, "/repos/sample/lib.py"),
    ]

    for answer in answers:
        assert answer["status"] == "missing_commit"
        assert str(corpus.clones) not in json.dumps(answer)


def test_a_long_declaration_says_its_excerpt_is_cut(corpus):
    answer = query_repo(
        corpus.code, corpus.clones, "sample", "x", symbol="long_function"
    )

    [record] = answer["evidence"]
    assert (record["start_line"], record["end_line"]) == (1, 19)
    assert len(record["excerpt"].split("\n")) == 12 and record["truncated"] is True
    # Nothing was left out of the answer itself.
    assert answer["truncated"] is False


def test_read_file_past_the_end_and_an_empty_file(corpus):
    past = read_file(corpus.code, corpus.clones, "/repos/sample/job.py", offset=100)
    empty = read_file(corpus.code, corpus.clones, "/repos/sample/pkg/__init__.py")

    assert (past["status"], past["total_lines"]) == ("out_of_range", 4)
    assert "content" not in past
    assert (empty["status"], empty["content"], empty["total_lines"]) == ("ok", "", 0)
    assert empty["start_line"] is None and empty["end_line"] is None


def test_an_unfound_symbol_embeds_the_question_once(corpus):
    answer = query_repo(
        corpus.code,
        corpus.clones,
        "sample",
        "Where is it defined?",
        symbol="nothing_here",
    )

    assert answer["status"] == "ok"  # excerpts by meaning
    assert len(corpus.embedded) == 1


def test_chunk_counts_are_of_code_chunks_only(corpus):
    total = corpus.code.get_structure("sample").chunk_count
    corpus.database.execute(
        "UPDATE chunks SET category = 'manual'"
        " WHERE source_id = 'sample' AND source_uri = 'lib.py'"
    )
    corpus.database.commit()

    assert corpus.code.get_structure("sample").chunk_count == total - 1
    assert corpus.code.status().chunks == total - 1


@pytest.mark.parametrize(
    "path,caller", [("star.py", "star_match"), ("rest.py", "rest_match")]
)
def test_a_pattern_capture_shadows_an_import(clone, path, caller):
    clones, revision = clone
    row = a_row(
        revision, source_uri=path, dotted=caller, name=caller, start_line=2, end_line=5
    )
    store = FakeStore(revision, definitions=[row], search=[path])

    answer = query_repo(
        store, clones, "sample", "What does it call?", symbol=caller, intent="calls"
    )

    assert answer["status"] == "empty"


def test_a_file_named_in_the_question_wins_past_the_row_limit(clone):
    clones, revision = clone
    rows = [
        a_row(
            revision,
            source_uri=f"models/model_{i % 6}.c",
            language="c",
            dotted="Fq",
            name="Fq",
            end_line=1,
        )
        for i in range(evidence_module.DEFINITION_ROWS)
    ]
    rows.append(
        a_row(
            revision,
            source_uri="sphere.c",
            language="c",
            dotted="Fq",
            name="Fq",
            end_line=1,
        )
    )
    store = FakeStore(revision, definitions=rows)
    store.search = lambda query, **_: SearchResult(
        hits=[a_hit("sphere.c", revision, language="c")]
    )

    answer = query_repo(
        store, clones, "sample", "Where is the sphere amplitude defined?", symbol="Fq"
    )

    assert answer["evidence"][0]["path"] == "/repos/sample/sphere.c"
    assert answer["truncated"] is True


def test_package_checks_are_asked_once_per_request(clone, monkeypatch):
    clones, revision = clone
    row = a_row(
        revision,
        source_uri="pkg/job.py",
        dotted="many",
        name="many",
        start_line=2,
        end_line=42,
    )
    store = FakeStore(revision, definitions=[row])
    entry = source_module.IndexedSource.entry
    asked: list[str] = []

    def counting(self, path):
        asked.append(path)
        return entry(self, path)

    monkeypatch.setattr(source_module.IndexedSource, "entry", counting)

    answer = query_repo(
        store, clones, "sample", "What does it call?", symbol="many", intent="calls"
    )

    assert len(answer["evidence"]) == 8 and answer["truncated"] is True
    assert asked.count("pkg/__init__.py") == 1


# --------------------------------------------------------------------------- #
# Regressions from the step 3 review, round 2
# --------------------------------------------------------------------------- #


def a_located_hit(path, revision, text, start, end, **extra):
    """A search hit at real offsets, on line 1, as ingestion records it."""
    return a_hit(path, revision).model_copy(
        update={
            "text": text[start:end],
            "extra": {
                "start_index": start,
                "end_index": end,
                "start_line": 1,
                "end_line": 1,
                **extra,
            },
        }
    )


def test_a_match_the_excerpt_cannot_reach_is_cut_not_hidden(clone):
    clones, revision = clone
    line = FILES["long_line.json"]
    limit = evidence_module.MAX_EXCERPT_CHARS
    spans = [
        (7_800, 8_100),  # beyond the limit: dropped
        (limit - 200, limit),  # ends exactly at the limit: shown
        (0, 300),
    ]
    store = FakeStore(revision)
    hits = [
        a_located_hit("long_line.json", revision, line, start, end, is_doc=True)
        for start, end in spans
    ]
    store.search = lambda query, **_: SearchResult(hits=hits)

    answer = query_repo(
        store, clones, "sample", "Which values?", intent="documentation"
    )

    assert answer["truncated"] is True
    shown = answer["evidence"]
    assert len(shown) == 2
    for record, (start, end) in zip(shown, spans[1:], strict=True):
        # The whole match is in the excerpt; the line goes on past it.
        assert line[start:end] in record["excerpt"]
        assert record["truncated"] is True


def test_a_package_beside_a_module_leaves_the_call_unresolved(clone):
    clones, revision = clone
    row = a_row(
        revision,
        source_uri="cpkg/task.py",
        dotted="task",
        name="task",
        start_line=3,
        end_line=4,
    )
    store = FakeStore(revision, definitions=[row], search=["cpkg/task.py"])

    answer = query_repo(
        store, clones, "sample", "What does it call?", symbol="task", intent="calls"
    )

    assert answer["status"] == "empty"
    assert "cpkg/lib.py" not in json.dumps(answer)


def test_an_embedding_failure_is_not_a_missing_commit(corpus, monkeypatch):
    def failing(text):
        raise TimeoutError("embedding service")

    monkeypatch.setattr(corpus.store._embedder, "embed_query", failing)

    with pytest.raises(TimeoutError):
        query_repo(corpus.code, corpus.clones, "sample", "How is the model run?")


def test_a_stale_expected_revision_answers_retry_before_opening_the_clone(corpus):
    # The index moves to a commit the clone does not hold yet.
    corpus.database.execute(
        "UPDATE sources SET active_revision = %s WHERE source_id = 'sample'",
        ("1" * 40,),
    )
    corpus.database.commit()

    answer = read_file(
        corpus.code,
        corpus.clones,
        "/repos/sample/lib.py",
        expected_revision=corpus.revision,
    )

    assert answer["status"] == "retry"
    assert corpus.opened == []


def test_auto_keeps_what_the_declaration_pass_cut(clone, monkeypatch):
    clones, revision = clone
    monkeypatch.setattr(evidence_module, "MAX_FILES", 1)
    rows = [
        a_row(revision, source_uri="lib.py", dotted="Fq", name="Fq"),
        a_row(revision, source_uri="sphere.c", language="c", dotted="Fq", name="Fq"),
    ]
    store = FakeStore(revision, definitions=rows, search=["lib.py"])

    answers = [
        query_repo(store, clones, "sample", "Where is it?", symbol="Fq", intent=intent)
        for intent in ("definition", "auto")
    ]

    # sphere.c, which declares Fq, was not read: both answers say so.
    for answer in answers:
        assert answer["evidence"] == [] and answer["truncated"] is True


# --------------------------------------------------------------------------- #
# Step 4 follow-up: bounded git work for calls
# --------------------------------------------------------------------------- #


def test_import_lookups_are_bounded_before_any_package_check(tmp_path, monkeypatch):
    """40 distinct imports: git work stops at the lookup budget, and says so."""
    from juena_rag.repos import calls as calls_module

    modules = {f"many/m{i}.py": f"def f{i}():\n    return {i}\n" for i in range(40)}
    caller = "".join(f"from .m{i} import f{i}\n" for i in range(40))
    caller += "def caller():\n" + "".join(f"    f{i}()\n" for i in range(40))
    clones = tmp_path / "clones"
    revision = a_commit(
        clones / "sample",
        {"many/__init__.py": "", "many/caller.py": caller, **modules},
    )
    row = a_row(
        revision,
        source_uri="many/caller.py",
        dotted="caller",
        name="caller",
        start_line=41,
        end_line=81,
    )
    store = FakeStore(revision, definitions=[row])
    run = source_module.IndexedSource._git
    commands: list[str] = []

    def counting(self, *arguments, **kwargs):
        commands.append(arguments[0])
        return run(self, *arguments, **kwargs)

    monkeypatch.setattr(source_module.IndexedSource, "_git", counting)

    answer = query_repo(
        store, clones, "sample", "What does it call?", symbol="caller", intent="calls"
    )

    assert len(answer["evidence"]) == calls_module.MAX_TARGET_FILES
    assert answer["truncated"] is True
    # Without the budget, each of the 40 imports cost a package check.
    assert len(commands) < 2 * calls_module.MAX_IMPORT_LOOKUPS + 10


def test_both_call_passes_share_one_set_of_lookups(clone, monkeypatch):
    """The exact pass finds calls the row does not match; the search pass reuses them."""
    clones, revision = clone
    row = a_row(
        revision,
        source_uri="pkg/job.py",
        dotted="many",
        name="many",
        start_line=9,  # not where `many` starts, so the exact pass does not answer
        end_line=42,
    )
    store = FakeStore(revision, definitions=[row], search=["pkg/job.py"])
    entry = source_module.IndexedSource.entry
    asked: list[str] = []

    def counting(self, path):
        asked.append(path)
        return entry(self, path)

    monkeypatch.setattr(source_module.IndexedSource, "entry", counting)

    answer = query_repo(
        store, clones, "sample", "What does it call?", symbol="many", intent="calls"
    )

    assert answer["evidence"] and store.searches == 1
    assert asked.count("pkg/__init__.py") == 1
    assert asked.count("pkg/lib.py") == 1


# --------------------------------------------------------------------------- #
# A deadline for one call
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "ask",
    [
        lambda c, d: query_repo(c.code, c.clones, "sample", "How?", deadline=d),
        lambda c, d: search_text(c.code, c.clones, "sample", "Fq", deadline=d),
        lambda c, d: read_file(c.code, c.clones, "/repos/sample/lib.py", deadline=d),
    ],
    ids=["query-repo", "search-text", "read-file"],
)
def test_a_call_past_its_deadline_is_out_of_time_not_a_status(corpus, ask):
    """Not missing_commit: the clone is fine, the call ran out of time."""
    with pytest.raises(OutOfTime):
        ask(corpus, Deadline(0))

    assert corpus.embedded == []


def test_a_call_within_its_deadline_answers_as_without_one(corpus):
    question = ("sample", "Where is the amplitude computed?")

    assert query_repo(
        corpus.code, corpus.clones, *question, deadline=Deadline(60)
    ) == query_repo(corpus.code, corpus.clones, *question)


@contextmanager
def locked(database, statement):
    """Hold the locks ``statement`` takes; for 5 s at most, so that a wait nothing
    limits fails its test rather than hang it."""
    database.execute(statement)
    release = threading.Timer(5, database.rollback)
    release.start()
    try:
        yield
    finally:
        release.cancel()
        database.rollback()


LOCK_SOURCES = "LOCK TABLE sources IN ACCESS EXCLUSIVE MODE"

#: Every read of the code-only store, as evidence uses it.
READS = {
    "list_sources": lambda reader: reader.list_sources(),
    "get_structure": lambda reader: reader.get_structure("sample"),
    "definitions": lambda reader: reader.definitions(["Fq"], sources=["sample"]),
    "search": lambda reader: reader.search("How is it run?", sources=["sample"]),
    "status": lambda reader: reader.status(),
}


@pytest.mark.parametrize("read", READS)
def test_a_read_behind_a_lock_stops_at_the_deadline(corpus, read):
    embed = corpus.store._embedder.embed_query

    with locked(corpus.database, LOCK_SOURCES):
        started = time.monotonic()
        with pytest.raises(OutOfTime):
            READS[read](corpus.code.within(Deadline(0.3), embed))
        elapsed = time.monotonic() - started

    assert 0.3 <= elapsed < 2
    # The connection went back usable, and the lock was all that was wrong.
    assert READS[read](corpus.code.within(Deadline(30), embed))


@contextmanager
def no_free_connection(pool):
    held = [pool.getconn() for _ in range(pool.max_size)]
    try:
        yield
    finally:
        for connection in held:
            pool.putconn(connection)


@pytest.mark.parametrize("read", READS)
def test_a_read_without_a_free_connection_stops_at_the_deadline(corpus, read):
    embed = corpus.store._embedder.embed_query

    with no_free_connection(corpus.store._pool):
        started = time.monotonic()
        with pytest.raises(OutOfTime):
            READS[read](corpus.code.within(Deadline(0.3), embed))
        assert time.monotonic() - started < 2


def test_a_key_check_without_a_free_connection_stops_at_the_deadline(corpus):
    from juena_rag.store.keys import KEY_PREFIX, authenticate_in

    with no_free_connection(corpus.store._pool):
        started = time.monotonic()
        with pytest.raises(OutOfTime):
            authenticate_in(corpus.store, KEY_PREFIX + "x", Deadline(0.3))
        assert time.monotonic() - started < 2


def test_no_query_runs_after_an_embedding_that_came_too_late(corpus, monkeypatch):
    deadline = Deadline(30)

    def late(question):
        deadline.end = time.monotonic() - 1
        return [0.0] * 8

    reader = corpus.code.within(deadline, late)
    borrowed = []
    monkeypatch.setattr(
        corpus.store._pool, "connection", lambda **k: borrowed.append(k)
    )

    with pytest.raises(OutOfTime):
        reader.search("How is it run?", sources=["sample"])

    assert borrowed == []


def test_each_statement_gets_the_time_left_and_the_limit_stays_in_its_transaction(
    corpus,
):
    """The next user of the connection, such as /v1, has no limit."""
    from juena_rag.store.waits import connection_until, stop_at

    def limit(connection):
        return connection.execute(
            "SELECT setting::int FROM pg_settings WHERE name = 'statement_timeout'"
        ).fetchone()[0]

    deadline = Deadline(30)
    with connection_until(corpus.store._pool, deadline) as connection:
        stop_at(connection, deadline)
        first = limit(connection)
        deadline.end -= 20
        stop_at(connection, deadline)
        second = limit(connection)
        connection.commit()
        after = limit(connection)

    assert 20_000 < first <= 30_000 and 0 < second <= 10_000
    assert after == 0


def test_a_key_check_behind_a_lock_stops_at_the_deadline(corpus):
    from juena_rag.store.keys import authenticate_in, issue_key

    issued = issue_key(corpus.database, owner="anna", name="test")
    corpus.database.commit()

    # A row lock: the lookup passes, and the last-use update waits.
    with locked(corpus.database, "SELECT * FROM api_keys FOR UPDATE"):
        started = time.monotonic()
        with pytest.raises(OutOfTime):
            authenticate_in(corpus.store, issued.key, Deadline(0.3))
        elapsed = time.monotonic() - started

    assert 0.3 <= elapsed < 2
    assert authenticate_in(corpus.store, issued.key, Deadline(30))
