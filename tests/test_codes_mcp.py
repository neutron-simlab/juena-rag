"""codes-mcp over real HTTP: keys, the four tools, limits, redaction, /v1 unchanged.

A real uvicorn server on a loopback port serves the whole app -- `/v1` and
`/codes-mcp` -- with its lifespan, against the PostgreSQL test database and the
sample repository from `test_codes_query`. Clients are FastMCP's own and plain
httpx with redirects off, so nothing is answered by an in-memory shortcut that
would skip the key check.
"""

import json
import logging
import os
import socket
import threading
import time
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace

import pytest

pytest.importorskip("fastmcp")

import httpx
import psycopg
from fakes import FakeEmbedder
from test_codes_query import (  # noqa: F401
    FILES,
    LOCK_SOURCES,
    corpus,
    locked,
    needs_git,
)

from juena_rag.repos import evidence as evidence_module
from juena_rag.service import codes_mcp as codes_mcp_module
from juena_rag.service.codes_mcp import CallBudget, fit, fit_lines

pytestmark = needs_git

TOOLS = {"resolve-repo-id", "query-repo", "search-text", "read-file"}
LIST_TOOLS = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
MCP_HEADERS = {
    "Accept": "application/json, text/event-stream",
    "Content-Type": "application/json",
}


#: The public name a deployment's gateway would forward, allowed in `served`.
GATEWAY = "juena.example.org"


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def audit_logger_restored():
    """Undo `log_calls_to_stderr`, which `serve` applies to a module-wide logger."""
    audit = codes_mcp_module.logger
    saved = (audit.level, audit.propagate, list(audit.handlers))
    yield
    audit.setLevel(saved[0])
    audit.propagate = saved[1]
    audit.handlers[:] = saved[2]


class Lines(logging.Handler):
    """Collects what one logger emits, whatever the logging level elsewhere."""

    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())


def a_free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture
def served(corpus, request):  # noqa: F811 - the fixture imported above
    """The whole service on a loopback port, and a key for it.

    Parametrize it indirectly to give it a number of worker threads.
    """
    from juena_rag.service.app import create_app
    from juena_rag.service.codes_mcp import codes_mcp_app, create_codes_mcp
    from juena_rag.store.keys import authenticate_in, issue_key

    checked: list[str] = []

    def check(key, deadline):
        checked.append(key)
        return authenticate_in(corpus.store, key, deadline)

    budget = CallBudget(1000)
    server = create_codes_mcp(
        corpus.code,
        corpus.clones,
        embedder=corpus.store._embedder,
        check_key=check,
        budget=budget,
        descriptions={"sample": "A sample repository", "secret-manual": "SECRET"},
    )
    app = create_app(
        corpus.store,
        max_concurrency=getattr(request, "param", None),
        codes_mcp=codes_mcp_app(
            server,
            allowed_hosts=[GATEWAY],
            allowed_origins=[f"https://{GATEWAY}"],
        ),
    )
    issued = issue_key(corpus.database, owner="anna", name="test")
    corpus.database.commit()
    with serving(app) as base:
        yield SimpleNamespace(
            corpus=corpus,
            base=base,
            url=f"{base}/codes-mcp",
            key=issued.key,
            key_id=issued.record.key_id,
            budget=budget,
            checked=checked,
        )


@contextmanager
def serving(app):
    """Run ``app`` under uvicorn on a free loopback port; yield its base URL."""
    import uvicorn

    port = a_free_port()
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if time.monotonic() > deadline or not thread.is_alive():
            raise RuntimeError("the test server did not start")
        time.sleep(0.02)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(10)


def a_client(served, key=None):
    from fastmcp import Client
    from fastmcp.client.transports import StreamableHttpTransport

    return Client(
        StreamableHttpTransport(served.url, auth=key or served.key), timeout=30
    )


def post(served, body, **headers):
    return httpx.post(
        served.url,
        json=body,
        headers=MCP_HEADERS | headers,
        follow_redirects=False,
        timeout=30,
    )


def revoke(served, key_id):
    from juena_rag.store.keys import revoke_key

    assert revoke_key(served.corpus.database, key_id)
    served.corpus.database.commit()


async def call(client, tool, **arguments):
    result = await client.call_tool(tool, arguments)
    return result.structured_content


# --------------------------------------------------------------------------- #
# The route, and /v1 beside it
# --------------------------------------------------------------------------- #


def test_codes_mcp_answers_at_its_exact_path_without_a_redirect(served):
    response = post(served, LIST_TOOLS)

    assert response.status_code == 401
    assert "location" not in response.headers


def test_v1_is_unchanged_and_needs_no_key(served):
    health = httpx.get(f"{served.base}/v1/health", timeout=10)
    sources = httpx.get(f"{served.base}/v1/sources", timeout=10)

    assert health.status_code == 200 and health.json() == {"status": "ok"}
    # /v1 is not code-only: it still lists the manual, as before.
    assert {row["source_id"] for row in sources.json()} >= {"sample", "secret-manual"}
    assert served.checked == []


def test_an_unknown_path_is_not_found(served):
    response = httpx.get(f"{served.base}/no-such-path", follow_redirects=False)

    assert response.status_code == 404


# --------------------------------------------------------------------------- #
# Keys
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "spoil",
    ["missing", "unknown", "malformed", "basic", "expired", "revoked"],
)
def test_every_bad_key_gets_401(served, spoil):
    key = served.key
    headers = {"Authorization": f"Bearer {key}"}
    if spoil == "missing":
        headers = {}
    elif spoil == "unknown":
        headers = {"Authorization": "Bearer juena_k_" + "A" * 43}
    elif spoil == "malformed":
        headers = {"Authorization": "Bearer not-a-key"}
    elif spoil == "basic":
        headers = {"Authorization": "Basic YW5uYTpzZWNyZXQ="}
    elif spoil == "expired":
        served.corpus.database.execute(
            "UPDATE api_keys SET created_at = statement_timestamp() - interval '2 s',"
            " expires_at = statement_timestamp() - interval '1 s'"
            " WHERE key_id = %s",
            (served.key_id,),
        )
        served.corpus.database.commit()
    elif spoil == "revoked":
        revoke(served, served.key_id)

    response = post(served, LIST_TOOLS, **headers)

    assert response.status_code == 401
    assert "location" not in response.headers
    assert key not in response.text and key not in str(response.headers)


def test_a_valid_key_lists_exactly_the_four_read_only_tools(served):
    response = post(served, LIST_TOOLS, Authorization=f"Bearer {served.key}")

    assert response.status_code == 200
    tools = response.json()["result"]["tools"]
    assert {tool["name"] for tool in tools} == TOOLS
    # read-file takes exactly the paths search-text and query-repo may show.
    (read,) = [tool for tool in tools if tool["name"] == "read-file"]
    assert (
        read["inputSchema"]["properties"]["file_path"]["maxLength"]
        == evidence_module.MAX_PATH_CHARS
    )
    for tool in tools:
        assert tool["annotations"]["readOnlyHint"] is True
        # So "use juena" in a prompt finds them, the way "use context7" does.
        assert "JüNA" in tool["description"]


def test_the_instructions_tell_a_client_when_to_use_juena(served):
    initialize = {
        "jsonrpc": "2.0",
        "id": 0,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "0"},
        },
    }
    response = post(served, initialize, Authorization=f"Bearer {served.key}")
    instructions = response.json()["result"]["instructions"]

    assert '"use juena"' in instructions
    assert "cite its path, lines and revision" in instructions
    assert "Never invent a\ndeclaration, call target or citation" in instructions
    assert "only when it appears in a successful tool result" in instructions
    assert "Check function\nsignatures" in instructions
    # A stale expected_revision keeps answering retry, so retrying read-file alone
    # never recovers: the agent must refresh its evidence.
    assert (
        "if read-file returns retry, repeat query-repo or search-text" in instructions
    )
    assert "search-text finds the lines holding an exact text" in instructions
    assert "A text match alone does not establish\n   a call relationship" in (
        instructions
    )
    # A topic word as symbol finds only declarations of that name, and as a literal
    # search it matches every mention (benchmarked in the wording check).
    assert "Pass `symbol` only when you know a declaration's exact\n   name" in (
        instructions
    )
    assert "Search only for a text you\n   expect verbatim in the code" in instructions


@pytest.mark.anyio
async def test_a_key_revoked_between_calls_stops_the_next_call(served, monkeypatch):
    ran: list[str] = []
    resolve = evidence_module.resolve_repo_id
    monkeypatch.setattr(
        evidence_module,
        "resolve_repo_id",
        lambda *a, **k: ran.append("resolve") or resolve(*a, **k),
    )

    async with a_client(served) as client:
        await call(client, "resolve-repo-id")
        revoke(served, served.key_id)
        with pytest.raises(Exception) as refused:
            await call(client, "resolve-repo-id")

    # The second call reached the key check and stopped there: no tool ran.
    assert ran == ["resolve"]
    assert refused.value is not None
    assert (
        post(served, LIST_TOOLS, Authorization=f"Bearer {served.key}").status_code
        == 401
    )


# --------------------------------------------------------------------------- #
# The four tools, end to end
# --------------------------------------------------------------------------- #


@pytest.mark.anyio
async def test_resolve_query_and_read_agree_at_one_commit(served):
    async with a_client(served) as client:
        catalogue = await call(client, "resolve-repo-id", name="Sample")
        repo_id = catalogue["repositories"][0]["repo_id"]
        answer = await call(
            client,
            "query-repo",
            repo_id=repo_id,
            query="Where is Job.step defined?",
            symbol="Job.step",
            intent="definition",
        )
        record = answer["evidence"][0]
        lines = await call(
            client,
            "read-file",
            file_path=record["path"],
            offset=record["start_line"] - 1,
            limit=record["end_line"] - record["start_line"] + 1,
            expected_revision=answer["revision"],
        )

    assert catalogue["repositories"] == [
        {"repo_id": "sample", "title": "Sample", "description": "A sample repository"}
    ]
    assert answer["status"] == "ok" and answer["revision"] == served.corpus.revision
    assert record["path"] == "/repos/sample/job.py"
    shown = [line.split("\t", 1)[1] for line in lines["content"].split("\n")]
    assert "\n".join(shown) == record["excerpt"]


@pytest.mark.anyio
async def test_search_and_read_agree_at_one_commit(served):
    async with a_client(served) as client:
        found = await call(
            client,
            "search-text",
            repo_id="sample",
            text="def step(self, q):",
            path_glob="*.py",
        )
        match = found["matches"][0]
        lines = await call(
            client,
            "read-file",
            file_path=match["path"],
            offset=match["start_line"] - 1,
            limit=1,
            expected_revision=found["revision"],
        )

    assert found["status"] == "ok" and found["revision"] == served.corpus.revision
    assert (match["path"], match["start_line"]) == ("/repos/sample/job.py", 3)
    assert lines["content"].split("\t", 1)[1] == match["excerpt"]


@pytest.mark.anyio
async def test_the_manual_is_unreachable_through_every_tool(served):
    async with a_client(served) as client:
        answers = [
            await call(client, "resolve-repo-id", query="secret manual", name="SECRET"),
            await call(
                client, "query-repo", repo_id="secret-manual", query="calculate"
            ),
            await call(client, "read-file", file_path="/repos/secret-manual/secret.py"),
            await call(
                client, "search-text", repo_id="secret-manual", text="SECRET-CLONE"
            ),
        ]

    listed = {repository["repo_id"] for repository in answers[0]["repositories"]}
    assert listed == {"sample"}
    # Neither the manual's text, its description, nor its clone's file.
    assert "SECRET" not in json.dumps(answers)
    assert {answer["status"] for answer in answers[1:]} == {"unknown_repo"}


@pytest.mark.anyio
async def test_a_bad_argument_is_refused_with_our_message(served):
    from fastmcp.exceptions import ToolError

    async with a_client(served) as client:
        with pytest.raises(ToolError, match="symbol must be one name"):
            await call(
                client, "query-repo", repo_id="sample", query="x", symbol="not a name"
            )
        with pytest.raises(ToolError, match="text must be one line"):
            await call(client, "search-text", repo_id="sample", text="a\nb")


# --------------------------------------------------------------------------- #
# Limits
# --------------------------------------------------------------------------- #


@pytest.mark.anyio
async def test_the_call_budget_is_charged_before_any_embedding(served):
    served.budget.per_minute = 1
    from fastmcp.exceptions import ToolError

    async with a_client(served) as client:
        await call(client, "query-repo", repo_id="sample", query="How is it run?")
        embedded = len(served.corpus.embedded)
        with pytest.raises(ToolError, match="calls in the last minute"):
            await call(client, "query-repo", repo_id="sample", query="And then?")

    assert len(served.corpus.embedded) == embedded


# --------------------------------------------------------------------------- #
# The deadline, from a request's arrival, whatever it waits for
# --------------------------------------------------------------------------- #

ASK = {
    "resolve-repo-id": {},
    "query-repo": {"repo_id": "sample", "query": "How is it run?"},
    "search-text": {"repo_id": "sample", "text": "Fq"},
    "read-file": {"file_path": "/repos/sample/lib.py"},
}


@pytest.fixture
def audit():
    """The per-call log lines."""
    lines = Lines()
    codes_mcp_module.logger.setLevel(logging.INFO)
    codes_mcp_module.logger.addHandler(lines)
    return lines.lines


def milliseconds(line: str) -> int:
    return int(line.split(" ms=")[1].split()[0])


def ask(served, tool):
    """Call one tool in a single HTTP request; its result and how long it took."""
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": tool, "arguments": ASK[tool]},
    }
    started = time.monotonic()
    response = post(served, body, Authorization=f"Bearer {served.key}")
    return response, time.monotonic() - started


def is_stopped(response) -> bool:
    result = response.json()["result"]
    return result["isError"] and "stopped this call after" in str(result["content"])


@pytest.mark.parametrize("tool", ASK)
def test_a_call_behind_a_lock_on_the_index_is_stopped(served, monkeypatch, audit, tool):
    monkeypatch.setattr(codes_mcp_module, "CALL_SECONDS", 0.5)

    with locked(served.corpus.database, LOCK_SOURCES):
        response, elapsed = ask(served, tool)

    assert is_stopped(response) and elapsed < 2
    assert audit[0].startswith(
        f"codes-mcp key={served.key_id} tool={tool} outcome=timeout"
    )
    assert milliseconds(audit[0]) >= 500
    assert not ask(served, tool)[0].json()["result"]["isError"]


def test_an_answer_is_not_given_when_its_revision_check_cannot_finish(
    served, monkeypatch, audit
):
    """The lock comes after the file is found, before the check that the index has
    not moved: the text is ready, and still not returned."""
    monkeypatch.setattr(codes_mcp_module, "CALL_SECONDS", 1)
    opened = evidence_module._open

    with ExitStack() as stack:

        def then_locked(*args, **kwargs):
            found = opened(*args, **kwargs)
            stack.enter_context(locked(served.corpus.database, LOCK_SOURCES))
            return found

        monkeypatch.setattr(evidence_module, "_open", then_locked)
        response, elapsed = ask(served, "read-file")

    assert is_stopped(response) and elapsed < 3
    assert "calculate" not in response.text


def test_an_answer_that_is_ready_too_late_is_not_given(served, monkeypatch, audit):
    """Nothing is waiting any more, so only the last look at the clock stops it."""
    monkeypatch.setattr(codes_mcp_module, "CALL_SECONDS", 0.5)
    resolve = evidence_module.resolve_repo_id

    def slowly(*args, **kwargs):
        found = resolve(*args, **kwargs)
        time.sleep(0.6)
        return found

    monkeypatch.setattr(evidence_module, "resolve_repo_id", slowly)

    response, _ = ask(served, "resolve-repo-id")

    assert is_stopped(response) and "Sample" not in response.text
    assert "outcome=timeout" in audit[0]


@pytest.mark.parametrize("limit", ["KEY_SECONDS", "CALL_SECONDS"])
def test_a_key_check_behind_a_lock_is_a_503_at_its_limit(served, monkeypatch, limit):
    monkeypatch.setattr(codes_mcp_module, limit, 0.5)

    with locked(served.corpus.database, "LOCK TABLE api_keys IN ACCESS EXCLUSIVE MODE"):
        response, elapsed = ask(served, "read-file")

    assert response.status_code == 503
    assert response.text == codes_mcp_module.KEYS_UNAVAILABLE
    assert 0.5 <= elapsed < 2
    assert not ask(served, "read-file")[0].json()["result"]["isError"]


def test_a_key_that_is_checked_too_late_opens_nothing(served, monkeypatch):
    """Not even the list of tools, which no later look at the clock covers."""
    from juena_rag.store import keys

    checked = keys.authenticate

    def slow(connection, key, deadline):
        record = checked(connection, key)
        time.sleep(0.4)
        return record

    monkeypatch.setattr(keys, "authenticate", slow)
    listing = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    allowed = post(served, listing, Authorization=f"Bearer {served.key}")
    monkeypatch.setattr(codes_mcp_module, "KEY_SECONDS", 0.3)
    late = post(served, listing, Authorization=f"Bearer {served.key}")

    assert len(allowed.json()["result"]["tools"]) == 4
    assert late.status_code == 503 and late.text == codes_mcp_module.KEYS_UNAVAILABLE


@pytest.mark.parametrize("served", [1], indirect=True)
def test_a_request_is_not_kept_waiting_for_a_worker_v1_holds(served, monkeypatch):
    """One worker thread, held by /v1: the request ends at the deadline, not when
    /v1 does, and /v1 is not cut short."""
    monkeypatch.setattr(codes_mcp_module, "CALL_SECONDS", 0.5)
    release, held = threading.Event(), threading.Event()
    listed = served.corpus.store.list_sources

    def slow():
        held.set()
        release.wait(5)
        return listed()

    monkeypatch.setattr(served.corpus.store, "list_sources", slow)
    v1 = []
    slow_v1 = threading.Thread(
        target=lambda: v1.append(httpx.get(f"{served.base}/v1/sources", timeout=30))
    )
    slow_v1.start()
    assert held.wait(10)
    try:
        response, elapsed = ask(served, "read-file")
        still_held = slow_v1.is_alive()
    finally:
        release.set()
        slow_v1.join(10)

    assert response.status_code == 503 and elapsed < 2 and still_held
    assert served.checked == []
    assert v1[0].status_code == 200
    assert not ask(served, "read-file")[0].json()["result"]["isError"]


@pytest.mark.anyio
async def test_work_without_a_free_worker_never_starts():
    import anyio
    import anyio.to_thread

    from juena_rag.deadline import Deadline, OutOfTime

    release = threading.Event()
    ran = []
    elapsed = 0.0
    limiter = anyio.to_thread.current_default_thread_limiter()
    tokens = limiter.total_tokens
    limiter.total_tokens = 1
    try:
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(anyio.to_thread.run_sync, release.wait, 5)
            await anyio.sleep(0.1)
            started = time.monotonic()
            with pytest.raises(OutOfTime):
                await codes_mcp_module._in_worker(Deadline(0.3), ran.append, 1)
            elapsed = time.monotonic() - started
            release.set()
    finally:
        release.set()
        limiter.total_tokens = tokens

    assert 0.3 <= elapsed < 2 and ran == []


def test_an_embedding_never_starts_after_the_deadline():
    from juena_rag.deadline import Deadline, OutOfTime

    class Asked(FakeEmbedder):
        async def embed_query_async(self, text, within):
            raise AssertionError("asked after the deadline")

    with pytest.raises(OutOfTime):
        codes_mcp_module._embed_from_worker(Deadline(0), Asked(), "How?")


@pytest.mark.anyio
@pytest.mark.parametrize(("call_seconds", "embed_seconds"), [(20, 2), (2, 10)])
async def test_a_stalled_tls_handshake_is_given_up_early(
    monkeypatch, call_seconds, embed_seconds
):
    """Within less than half the time left, whichever limit is the nearer one, since
    connecting and the handshake may each take that long."""
    import openai
    from embedserver import DIMENSION, silent_tls_server

    from juena_rag.deadline import Deadline
    from juena_rag.embedding.blablador import BlabladorEmbedder

    monkeypatch.setattr(codes_mcp_module, "EMBED_SECONDS", embed_seconds)
    with silent_tls_server() as (url, open_for):
        embedder = BlabladorEmbedder(
            api_key="unused", base_url=url, dimension=DIMENSION, max_retries=0
        )
        deadline = Deadline(call_seconds)
        with pytest.raises(openai.APITimeoutError):
            await codes_mcp_module._in_worker(
                deadline,
                codes_mcp_module._embed_from_worker,
                deadline,
                embedder,
                "How?",
            )

        assert open_for.get(timeout=3) < 1  # less than half of the 2 s
        await embedder.aclose()


def test_a_query_someone_else_cancels_is_an_error_not_a_timeout(served, audit):
    """Such as an administrator: the call had almost all its time left."""
    database = served.corpus.database

    def cancel_the_blocked_query():
        # On a connection of its own: `database` holds the lock.
        with psycopg.connect(os.environ["JUENA_RAG_TEST_DSN"]) as admin:
            for _ in range(200):
                if admin.execute(
                    "SELECT pg_cancel_backend(pid) FROM pg_stat_activity"
                    " WHERE %s = ANY(pg_blocking_pids(pid))",
                    (database.info.backend_pid,),
                ).fetchone():
                    return
                time.sleep(0.02)

    with locked(database, LOCK_SOURCES):
        admin = threading.Thread(target=cancel_the_blocked_query)
        admin.start()
        response, elapsed = ask(served, "read-file")
        admin.join(10)

    result = response.json()["result"]
    assert result["isError"] and codes_mcp_module.FAILED in str(result["content"])
    assert elapsed < 4
    assert "outcome=error" in audit[0] and "error=QueryCanceled@" in audit[0]


def test_the_embedding_client_is_closed_when_the_service_stops(corpus):  # noqa: F811
    from embedserver import DIMENSION, embedding_server

    from juena_rag.embedding.blablador import BlabladorEmbedder
    from juena_rag.service.app import create_app
    from juena_rag.service.codes_mcp import codes_mcp_app, create_codes_mcp
    from juena_rag.store.keys import authenticate_in, issue_key

    key = issue_key(corpus.database, owner="anna", name="test").key
    corpus.database.commit()
    with embedding_server() as embeddings:
        embedder = BlabladorEmbedder(
            api_key="unused", base_url=embeddings.url, dimension=DIMENSION
        )
        server = create_codes_mcp(
            corpus.code,
            corpus.clones,
            embedder=embedder,
            check_key=lambda token, by: authenticate_in(corpus.store, token, by),
            budget=CallBudget(1000),
        )
        app = create_app(corpus.store, codes_mcp=codes_mcp_app(server))
        with serving(app) as base:
            running = SimpleNamespace(url=f"{base}/codes-mcp", key=key)
            assert not ask(running, "query-repo")[0].json()["result"]["isError"]
            client = embedder._async_client
            assert embeddings.asked and not client.is_closed()

    assert client.is_closed()


def test_the_time_a_key_check_takes_counts_against_the_call(served, monkeypatch, audit):
    """The deadline and the logged duration both start at arrival, not at the tool:
    neither the check nor the tool is too slow alone."""
    from juena_rag.store import keys

    checked, resolve = keys.authenticate, evidence_module.resolve_repo_id

    def slow_check(*args):
        time.sleep(0.4)
        return checked(*args)

    def slow_tool(*args, **kwargs):
        time.sleep(0.4)
        return resolve(*args, **kwargs)

    monkeypatch.setattr(keys, "authenticate", slow_check)
    monkeypatch.setattr(evidence_module, "resolve_repo_id", slow_tool)
    assert not ask(served, "resolve-repo-id")[0].json()["result"]["isError"]
    monkeypatch.setattr(codes_mcp_module, "CALL_SECONDS", 0.6)
    assert is_stopped(ask(served, "resolve-repo-id")[0])

    assert [line.split("outcome=")[1].split()[0] for line in audit] == ["ok", "timeout"]
    assert all(milliseconds(line) >= 800 for line in audit)


def test_the_budget_frees_up_after_a_minute():
    now = [0.0]
    budget = CallBudget(2, clock=lambda: now[0])

    assert budget.charge("a") == 0 and budget.charge("a") == 0
    assert budget.charge("a") == pytest.approx(60)
    assert budget.charge("b") == 0  # per key
    now[0] = 60.5
    assert budget.charge("a") == 0


@pytest.mark.anyio
async def test_query_repo_answers_fit_the_byte_budget(served, monkeypatch):
    monkeypatch.setattr(codes_mcp_module, "QUERY_REPO_MAX_BYTES", 1200)

    async with a_client(served) as client:
        answer = await call(
            client, "query-repo", repo_id="sample", query="Fq", intent="definition"
        )

    assert len(json.dumps(answer, ensure_ascii=False).encode()) <= 1200
    assert answer["truncated"] is True and answer["evidence"]


@pytest.mark.anyio
async def test_search_text_answers_fit_the_byte_budget(served, monkeypatch):
    monkeypatch.setattr(codes_mcp_module, "SEARCH_TEXT_MAX_BYTES", 700)

    async with a_client(served) as client:
        answer = await call(client, "search-text", repo_id="sample", text="Fq(")

    assert len(json.dumps(answer, ensure_ascii=False).encode()) <= 700
    assert answer["truncated"] is True and answer["matches"]
    # The matches kept are the first ones, in path order.
    paths = [match["path"] for match in answer["matches"]]
    assert paths == sorted(paths)


@pytest.mark.anyio
async def test_search_text_embeds_nothing(served):
    async with a_client(served) as client:
        await call(client, "search-text", repo_id="sample", text="calculate")

    assert served.corpus.embedded == []


def test_fit_drops_the_lowest_ranked_items_first():
    answer = {"status": "ok", "truncated": False, "evidence": ["a" * 100, "b" * 100]}

    fitted = fit(answer, "evidence", 160)

    assert fitted["evidence"] == ["a" * 100] and fitted["truncated"] is True
    assert fit(answer, "evidence", 10_000) is answer


def test_fit_lines_keeps_the_first_lines_and_their_numbers():
    content = "\n".join(f"{n:6d}\t{'x' * 50}" for n in range(1, 41))
    answer = {
        "status": "ok",
        "start_line": 1,
        "end_line": 40,
        "truncated": False,
        "content": content,
    }

    fitted = fit_lines(answer, 1000)

    assert len(json.dumps(fitted).encode()) <= 1000
    shown = fitted["content"].split("\n")
    assert fitted["end_line"] == len(shown) < 40 and fitted["truncated"] is True
    assert shown[0].startswith("     1\t")


# --------------------------------------------------------------------------- #
# What callers and logs see
# --------------------------------------------------------------------------- #


@pytest.mark.anyio
@pytest.mark.parametrize("kind", [RuntimeError, ValueError, KeyError])
async def test_an_internal_failure_reaches_neither_caller_nor_log_with_its_details(
    served, monkeypatch, caplog, kind
):
    """A ValueError from the embedder is not one of our argument checks."""
    from fastmcp.exceptions import ToolError

    def failing(text):
        raise kind("postgresql://user:hunter2@db/corpus is down")

    monkeypatch.setattr(served.corpus.store._embedder, "embed_query", failing)
    caplog.set_level(logging.DEBUG)
    lines = Lines()
    codes_mcp_module.logger.addHandler(lines)

    async with a_client(served) as client:
        with pytest.raises(ToolError) as failed:
            await call(client, "query-repo", repo_id="sample", query="How is it run?")

    assert str(failed.value) == codes_mcp_module.FAILED
    assert "hunter2" not in caplog.text and "postgresql" not in caplog.text
    assert [line.split(" ms=")[0] for line in lines.lines] == [
        f"codes-mcp key={served.key_id} tool=query-repo outcome=error"
    ]
    assert f" error={kind.__name__}@test_codes_mcp.py:" in lines.lines[0]


@pytest.mark.anyio
async def test_our_own_argument_checks_still_reach_the_caller(served):
    from fastmcp.exceptions import ToolError

    async with a_client(served) as client:
        with pytest.raises(ToolError, match="query must be 1 to"):
            await call(client, "query-repo", repo_id="sample", query="   ")


@pytest.mark.anyio
async def test_logs_name_the_key_id_never_the_key(served, caplog):
    caplog.set_level(logging.DEBUG)

    async with a_client(served) as client:
        await call(client, "resolve-repo-id")
        await call(client, "read-file", file_path="/repos/sample/lib.py")
    post(served, LIST_TOOLS, Authorization=f"Bearer {served.key}x")

    assert served.key not in caplog.text
    lines = [r.getMessage() for r in caplog.records if r.name == "juena_rag.codes_mcp"]
    assert lines == [
        f"codes-mcp key={served.key_id} tool=resolve-repo-id outcome=ok ms="
        + lines[0].rsplit("ms=", 1)[1],
        f"codes-mcp key={served.key_id} tool=read-file outcome=ok ms="
        + lines[1].rsplit("ms=", 1)[1],
    ]


# --------------------------------------------------------------------------- #
# `juena-rag serve` turning codes-mcp on
# --------------------------------------------------------------------------- #


def settings_for(store, tmp_path, **overrides):
    from dataclasses import replace

    from juena_rag.service.settings import ServiceSettings

    return replace(ServiceSettings(dsn="unused", repo_dir=str(tmp_path)), **overrides)


def test_serve_refuses_codes_mcp_without_a_clone_directory(store, tmp_path, capsys):
    from juena_rag.service.cli import _codes_mcp

    missing = tmp_path / "nowhere"

    assert (
        _codes_mcp(store, settings_for(store, tmp_path, repo_dir=str(missing)), None)
        is None
    )
    assert "is not a directory" in capsys.readouterr().err


def test_serve_refuses_codes_mcp_without_the_key_table(
    store, database, tmp_path, capsys
):
    from juena_rag.service.cli import _codes_mcp

    database.execute("DROP TABLE api_keys")
    database.commit()

    assert _codes_mcp(store, settings_for(store, tmp_path), None) is None
    assert "migrate_api_keys()" in capsys.readouterr().err


def test_serve_lists_descriptions_from_the_repository_config(
    store, tmp_path, monkeypatch
):
    pytest.importorskip("yaml")
    from juena_rag.service import cli

    config = tmp_path / "repositories.yaml"
    config.write_text(
        "repositories:\n"
        "  - id: sample\n"
        "    description: Small-angle models\n"
        "    source: {url: 'https://a.invalid/x.git'}\n"
        "    chunk_size: 400\n"
        "    chunk_overlap: 50\n"
    )
    seen = {}
    monkeypatch.setattr(
        codes_mcp_module,
        "create_codes_mcp",
        lambda *a, **k: seen.update(k) or codes_mcp_module.FastMCP("x"),
    )

    app = cli._codes_mcp(
        store, settings_for(store, tmp_path, repo_config=str(config)), None
    )

    assert app is not None
    assert seen["descriptions"] == {"sample": "Small-angle models"}
    assert seen["budget"].per_minute == 60


def test_settings_read_the_codes_mcp_variables(monkeypatch):
    from juena_rag.service.settings import ServiceSettings

    monkeypatch.setenv("JUENA_RAG_DSN", "postgresql://x")
    monkeypatch.setenv("JUENA_RAG_REPO_DIR", "/data/repos")
    monkeypatch.setenv("JUENA_RAG_REPO_CONFIG", "/config/repositories.yaml")
    monkeypatch.setenv("JUENA_RAG_MCP_CALLS_PER_MINUTE", "30")

    settings = ServiceSettings.from_env()

    assert settings.repo_dir == "/data/repos"
    assert settings.repo_config == "/config/repositories.yaml"
    assert settings.mcp_calls_per_minute == 30


def test_without_a_clone_directory_the_service_is_v1_alone(monkeypatch):
    from juena_rag.service.settings import ServiceSettings

    monkeypatch.setenv("JUENA_RAG_DSN", "postgresql://x")
    monkeypatch.delenv("JUENA_RAG_REPO_DIR", raising=False)

    assert ServiceSettings.from_env().repo_dir is None


# --------------------------------------------------------------------------- #
# Host and Origin, checked before the key
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        ({}, 200),
        ({"Host": GATEWAY}, 200),
        ({"Origin": f"https://{GATEWAY}"}, 200),
        ({"Origin": "http://localhost:3000"}, 200),
        ({"Origin": "https://attacker.example"}, 403),
        ({"Host": "attacker.example"}, 421),
        ({"Host": "attacker.example", "Origin": "https://attacker.example"}, 421),
    ],
)
def test_host_and_origin_are_checked_before_the_key(served, headers, status):
    response = post(served, LIST_TOOLS, Authorization=f"Bearer {served.key}", **headers)

    assert response.status_code == status
    # A refused Host or Origin costs no key lookup.
    assert served.checked == ([served.key] if status == 200 else [])


# --------------------------------------------------------------------------- #
# /v1 answers exactly as it does without codes-mcp
# --------------------------------------------------------------------------- #

ROUTING = [
    ("GET", "/v1/health"),
    ("GET", "/v1/health/"),
    ("POST", "/v1/search/"),
    ("POST", "/v1/health"),
    ("GET", "/v1/search"),
    ("GET", "/v1/missing"),
    ("GET", "/nowhere"),
]


def test_v1_routing_is_identical_with_and_without_codes_mcp(served):
    from fastapi.testclient import TestClient

    from juena_rag.service.app import create_app

    def answers(app):
        with TestClient(app, follow_redirects=False) as client:
            return [
                (
                    response.status_code,
                    response.headers.get("location"),
                    response.headers.get("content-type"),
                    response.text,
                )
                for response in (
                    client.request(method, path, json={}) for method, path in ROUTING
                )
            ]

    plain = answers(create_app(served.corpus.store))
    with_mcp = httpx.Client(base_url=served.base, follow_redirects=False)
    served_answers = [
        (
            response.status_code,
            response.headers.get("location", "").replace(
                served.base, "http://testserver"
            )
            or None,
            response.headers.get("content-type"),
            response.text,
        )
        for response in (
            with_mcp.request(method, path, json={}) for method, path in ROUTING
        )
    ]

    assert served_answers == plain
    statuses = dict(zip(ROUTING, (status for status, *_ in plain), strict=True))
    assert statuses[("GET", "/v1/health/")] == 307
    assert statuses[("POST", "/v1/health")] == 405
    # FastAPI's own slash redirect, the only answer codes-mcp adds beside its path.
    slash = with_mcp.post("/codes-mcp/", json={})
    assert (slash.status_code, slash.headers["location"]) == (307, served.url)


# --------------------------------------------------------------------------- #
# Byte budgets: an oversized record is skipped, not the ones after it
# --------------------------------------------------------------------------- #


def test_fit_skips_an_oversized_record_and_keeps_the_ones_after_it():
    big = {"path": "/repos/s/big.md", "excerpt": "ü" * 9000}
    small = [{"path": f"/repos/s/{n}.py", "excerpt": "x" * 100} for n in range(3)]
    answer = {"status": "ok", "truncated": False, "evidence": [big, *small]}

    fitted = fit(answer, "evidence", 16 * 1024)

    assert fitted["status"] == "ok" and fitted["truncated"] is True
    assert fitted["evidence"] == small
    assert len(json.dumps(fitted, ensure_ascii=False).encode()) <= 16 * 1024


def test_fit_answers_empty_when_no_record_fits():
    answer = {"status": "ok", "truncated": False, "evidence": [{"excerpt": "ü" * 9000}]}

    fitted = fit(answer, "evidence", 16 * 1024)

    assert fitted == {"status": "empty", "truncated": True, "evidence": []}


def test_fit_lines_finds_the_longest_prefix_in_few_encodings(monkeypatch):
    lines = [f"{n:>6}\t" + "y" * 1000 for n in range(1, 501)]
    answer = {
        "status": "ok",
        "start_line": 1,
        "end_line": 500,
        "truncated": False,
        "content": "\n".join(lines),
    }
    encodings = []
    real = codes_mcp_module._size
    monkeypatch.setattr(
        codes_mcp_module, "_size", lambda a: encodings.append(1) or real(a)
    )

    fitted = fit_lines(answer, 32 * 1024)

    kept = fitted["content"].split("\n")
    assert kept == lines[: len(kept)] and fitted["end_line"] == len(kept)
    assert real(fitted) <= 32 * 1024
    assert real(fitted | {"content": "\n".join(lines[: len(kept) + 1])}) > 32 * 1024
    assert len(encodings) <= 12


# --------------------------------------------------------------------------- #
# Configuration that cannot work is refused at startup
# --------------------------------------------------------------------------- #


def test_a_call_limit_below_one_is_refused(monkeypatch):
    from juena_rag.service.settings import ServiceSettings

    monkeypatch.setenv("JUENA_RAG_DSN", "postgresql://x")
    monkeypatch.setenv("JUENA_RAG_MCP_CALLS_PER_MINUTE", "0")

    with pytest.raises(ValueError, match="must be 1 or more"):
        ServiceSettings.from_env()


def test_settings_read_the_host_and_origin_lists(monkeypatch):
    from juena_rag.service.settings import ServiceSettings

    monkeypatch.setenv("JUENA_RAG_DSN", "postgresql://x")
    monkeypatch.setenv("JUENA_RAG_MCP_ALLOWED_HOSTS", " a.example , b.example,")
    monkeypatch.setenv("JUENA_RAG_MCP_ALLOWED_ORIGINS", "https://a.example")

    settings = ServiceSettings.from_env()

    assert settings.mcp_allowed_hosts == ("a.example", "b.example")
    assert settings.mcp_allowed_origins == ("https://a.example",)


@pytest.mark.parametrize(
    "config", [None, "repositories: [ {", "repositories: [ {id: x} ]", "[1, 2]"]
)
def test_an_unreadable_repository_config_is_refused(store, tmp_path, capsys, config):
    pytest.importorskip("yaml")
    from juena_rag.service.cli import _codes_mcp

    path = tmp_path / "repositories.yaml"
    if config is not None:
        path.write_text(config)

    assert (
        _codes_mcp(store, settings_for(store, tmp_path, repo_config=str(path)), None)
        is None
    )
    assert "cannot be read" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# The real `juena-rag serve`, with its default logging
# --------------------------------------------------------------------------- #

RUN_SERVE = """
import sys
import juena_rag.service.codes_mcp as codes_mcp

codes_mcp.CALL_SECONDS, codes_mcp.EMBED_SECONDS = {call!r}, {embed!r}

from juena_rag.service.cli import main
sys.exit(main(["serve", "--port", {port!r}]))
"""


@contextmanager
def juena_rag_serve(served, embeddings, *, call=20, embed=10, **variables):
    """The real ``juena-rag serve`` in a process of its own, embedding against
    ``embeddings``. Yields where it is; its output is there once it has stopped."""
    import signal
    import subprocess
    import sys

    from embedserver import DIMENSION
    from psycopg.conninfo import make_conninfo

    namespace = served.corpus.database.execute("SELECT current_schema()").fetchone()[0]
    served.corpus.database.commit()
    port = a_free_port()
    environment = os.environ | {
        "JUENA_RAG_DSN": make_conninfo(
            os.environ["JUENA_RAG_TEST_DSN"],
            options=f"-c search_path={namespace},public",
        ),
        "JUENA_RAG_REPO_DIR": str(served.corpus.clones),
        "BLABLADOR_API_KEY": "unused",
        "BLABLADOR_BASE_URL": embeddings.url,
        "BLABLADOR_EMBEDDING_MODEL": "fake-embedder",
        "BLABLADOR_EMBEDDING_DIMENSION": str(DIMENSION),
        **variables,
    }
    environment.pop("JUENA_RAG_REPO_CONFIG", None)
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            RUN_SERVE.format(call=call, embed=embed, port=str(port)),
        ],
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    base = f"http://127.0.0.1:{port}"
    running = SimpleNamespace(
        base=base, url=f"{base}/codes-mcp", key=served.key, stdout="", stderr=""
    )
    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                httpx.get(f"{base}/v1/health", timeout=1)
                break
            except httpx.TransportError:
                if time.monotonic() > deadline or process.poll() is not None:
                    raise RuntimeError("serve did not start") from None
                time.sleep(0.1)
        embeddings.asked.clear()  # the width check at startup
        yield running
    finally:
        process.send_signal(signal.SIGINT)
        running.stdout, running.stderr = process.communicate(timeout=30)


def outcomes(running) -> list[str]:
    return [
        line.split("outcome=")[1].split()[0]
        for line in running.stderr.splitlines()
        if "codes-mcp key=" in line
    ]


def test_serve_writes_one_audit_line_per_call_with_its_default_logging(served):
    from embedserver import embedding_server

    with (
        embedding_server() as embeddings,
        juena_rag_serve(
            served, embeddings, JUENA_RAG_MCP_CALLS_PER_MINUTE="2"
        ) as running,
    ):
        answers = [
            ask(running, "resolve-repo-id")[0].json()["result"]["isError"]
            for _ in range(3)
        ]

    assert answers == [False, False, True]
    assert "20 s a call, at most 10 of them to embed" in running.stdout
    audit = [line for line in running.stderr.splitlines() if "codes-mcp key=" in line]
    assert [line.split(" ms=")[0] for line in audit] == [
        f"INFO:     codes-mcp key={served.key_id} tool=resolve-repo-id outcome=ok",
        f"INFO:     codes-mcp key={served.key_id} tool=resolve-repo-id outcome=ok",
        f"INFO:     codes-mcp key={served.key_id} tool=resolve-repo-id outcome=limited",
    ]
    assert served.key not in running.stdout + running.stderr


@pytest.mark.parametrize(
    ("limits", "outcome", "message"),
    [
        ({"call": 1, "embed": 10}, "timeout", "stopped this call after 1 s"),
        ({"call": 20, "embed": 1}, "error", codes_mcp_module.FAILED),
    ],
    ids=["the call's deadline", "the embedding's own limit"],
)
def test_serve_stops_an_embedding_that_arrives_in_pieces(
    served, limits, outcome, message
):
    """Each piece comes well within the client's timeout, the whole takes 8 s: only a
    limit on elapsed time stops it. One worker thread, so the next call shows that
    the stopped one gave it back."""
    from embedserver import embedding_server

    with (
        embedding_server() as embeddings,
        juena_rag_serve(
            served, embeddings, **limits, JUENA_RAG_MAX_CONCURRENCY="1"
        ) as running,
    ):
        embeddings.drip = 0.4
        response, elapsed = ask(running, "query-repo")
        hung_up = embeddings.hung_up.wait(3)
        embeddings.drip = 0
        again, soon = ask(running, "query-repo")

    result = response.json()["result"]
    assert result["isError"] and message in str(result["content"])
    assert 1 <= elapsed < 3
    assert hung_up  # the request was cancelled, not left running
    assert soon < 1 and again.json()["result"]["structuredContent"]["evidence"]
    assert outcomes(running) == [outcome, "ok"]
    # The embedding's own limit is an error, and its line says which.
    assert ("error=TimeoutError@codes_mcp.py:" in running.stderr) == (
        outcome == "error"
    )


def test_serve_asks_once_for_codes_mcp_and_retries_for_v1(served):
    from embedserver import embedding_server

    question = {"query": "How is it run?"}
    with (
        embedding_server() as embeddings,
        juena_rag_serve(served, embeddings) as running,
    ):
        embeddings.refuse = 1
        failed = ask(running, "query-repo")[0].json()["result"]
        for_mcp = len(embeddings.asked)
        embeddings.refuse = 1
        answered = httpx.post(f"{running.base}/v1/search", json=question, timeout=30)
        for_v1 = len(embeddings.asked) - for_mcp

    assert failed["isError"] and codes_mcp_module.FAILED in str(failed["content"])
    assert for_mcp == 1
    assert answered.status_code == 200 and for_v1 == 2


# --------------------------------------------------------------------------- #
# A key check that fails is a 503, not a 500, and its message stays out of logs
# --------------------------------------------------------------------------- #


def test_a_failed_key_lookup_answers_503_and_logs_no_details(
    served, monkeypatch, caplog
):
    from juena_rag.store import keys

    def unavailable(connection, key, deadline):
        raise psycopg.OperationalError(
            "connection to server at db (10.0.0.5), port 5432 failed: password=hunter2"
        )

    caplog.set_level(logging.DEBUG)
    monkeypatch.setattr(keys, "authenticate", unavailable)

    response = post(served, LIST_TOOLS, Authorization=f"Bearer {served.key}")

    assert response.status_code == 503
    assert response.text == codes_mcp_module.KEYS_UNAVAILABLE
    assert "hunter2" not in caplog.text and "10.0.0.5" not in caplog.text
    assert served.key not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)
    assert "codes-mcp key check failed: error=OperationalError@" in caplog.text

    # Fails closed while the lookup is down, and recovers with it.
    monkeypatch.undo()
    assert (
        post(served, LIST_TOOLS, Authorization=f"Bearer {served.key}").status_code
        == 200
    )
    assert post(served, LIST_TOOLS, Authorization="Bearer juena_k_x").status_code == 401


# --------------------------------------------------------------------------- #
# Descriptions from repositories.yaml
# --------------------------------------------------------------------------- #

ENTRY = """repositories:
  - id: sample
    description:{description}
    chunk_size: 400
    chunk_overlap: 20
    source:
      url: https://example.invalid/sample.git
"""


@pytest.mark.parametrize(("description", "expected"), [("", ""), (" Models", "Models")])
def test_a_blank_description_lists_as_empty(
    store, tmp_path, monkeypatch, description, expected
):
    pytest.importorskip("yaml")
    from juena_rag.service import cli

    config = tmp_path / "repositories.yaml"
    config.write_text(ENTRY.format(description=description))
    seen = {}
    monkeypatch.setattr(
        codes_mcp_module,
        "create_codes_mcp",
        lambda *a, **k: seen.update(k) or codes_mcp_module.FastMCP("x"),
    )

    assert cli._codes_mcp(
        store, settings_for(store, tmp_path, repo_config=str(config)), None
    )
    assert seen["descriptions"] == {"sample": expected}


def test_resolve_lists_a_repository_whose_description_was_blank(served):
    """The reviewer's failure: `resolve-repo-id` joining a None description."""
    from juena_rag.repos import evidence

    answer = evidence.resolve_repo_id(
        served.corpus.code, query="sample", descriptions={"sample": ""}
    )

    assert [r["repo_id"] for r in answer["repositories"]][:1] == ["sample"]


def test_a_description_that_is_not_text_is_refused(store, tmp_path, capsys):
    pytest.importorskip("yaml")
    from juena_rag.service.cli import _codes_mcp

    config = tmp_path / "repositories.yaml"
    config.write_text(ENTRY.format(description=" [1, 2]"))

    assert (
        _codes_mcp(store, settings_for(store, tmp_path, repo_config=str(config)), None)
        is None
    )
    assert "is not text" in capsys.readouterr().err
