"""A LangChain agent on codes-mcp, end to end: step 5's scripted run.

The agent is ``use-cases/codes-mcp/agent.py``, unchanged, against the whole
service on a loopback port with a real key. A scripted chat model stands in
for the LLM: it builds each call from the previous tool's answer *as the model
sees it*, the ``ToolMessage``'s text, so an answer an agent could not use
fails here. The repository id and the file name are random, so nothing about
the answer can be written into the script.

Needs the ``agent-demo`` group: ``uv run --group agent-demo pytest``.
"""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest

pytest.importorskip("fastmcp")
# Its LangChainBetaWarning is left to show, as juena-core does: it is how anyone
# notices that the beta namespace changed.
pytest.importorskip("langchain.mcp")

from gitrepo import a_commit, git, needs_git
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field
from test_codes_mcp import serving

from juena_rag import ChunkBatch, SourceMetadata
from juena_rag.repos import IndexedSource
from juena_rag.repos import evidence as evidence_module

pytestmark = [needs_git, pytest.mark.anyio]

TOOLS = {"resolve-repo-id", "query-repo", "search-text", "read-file"}

AGENT_PATH = Path(__file__).parent.parent / "use-cases" / "codes-mcp" / "agent.py"
_spec = importlib.util.spec_from_file_location("codes_mcp_agent", AGENT_PATH)
assert _spec is not None and _spec.loader is not None
agent_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(agent_module)


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def fresh(store, database, tmp_path):
    """A repository with a random id and file, ingested and served, and a key."""
    pipeline = pytest.importorskip(
        "juena_rag.ingest.code.pipeline", exc_type=ImportError
    )
    repository = pytest.importorskip(
        "juena_rag.ingest.code.repository", exc_type=ImportError
    )
    from juena_rag.service.app import create_app
    from juena_rag.service.codes_mcp import CallBudget, codes_mcp_app, create_codes_mcp
    from juena_rag.store.code import CodeStore
    from juena_rag.store.keys import authenticate_in, issue_key

    tag = uuid4().hex[:8]
    repo_id, file, symbol = f"repo-{tag}", f"pkg/mod_{tag}.py", f"amplitude_{tag}"
    text = (
        '"""A module."""\n\nimport math\n\n\n'
        f"def {symbol}(q, radius):\n"
        '    """The sphere amplitude."""\n'
        "    x = q * radius\n"
        "    return 3 * (math.sin(x) - x * math.cos(x)) / x**3\n"
    )
    clones = tmp_path / "clones"
    revision = a_commit(clones / repo_id, {file: text, "pkg/__init__.py": ""})
    config = repository.RepoConfig(
        id=repo_id, name=repo_id, chunk_size=400, chunk_overlap=50
    )
    chunks, definitions = pipeline.collect(
        config, IndexedSource(clones / repo_id, revision), None
    )
    store.replace_source(
        ChunkBatch(
            source=SourceMetadata(
                source_id=repo_id, category="code", revision=revision, title=repo_id
            ),
            chunks=chunks,
            definitions=definitions,
        )
    )

    #: Whether each key check passed, in order: one per HTTP request.
    checked: list[bool] = []

    def check(key, deadline):
        record = authenticate_in(store, key, deadline)
        checked.append(record is not None)
        return record

    server = create_codes_mcp(
        CodeStore(store),
        clones,
        embedder=store._embedder,
        check_key=check,
        budget=CallBudget(1000),
    )
    issued = issue_key(database, owner="anna", name="agent test")
    database.commit()
    with serving(create_app(store, codes_mcp=codes_mcp_app(server))) as base:
        yield SimpleNamespace(
            url=f"{base}/codes-mcp",
            key=issued.key,
            key_id=issued.record.key_id,
            repo_id=repo_id,
            file=file,
            symbol=symbol,
            revision=revision,
            clone=clones / repo_id,
            lines=text.splitlines(),
            database=database,
            checked=checked,
        )


@pytest.fixture
def ran(monkeypatch):
    """The names of the evidence functions the server ran, in order."""
    names: list[str] = []
    for name in ("resolve_repo_id", "query_repo", "read_file"):
        real = getattr(evidence_module, name)
        monkeypatch.setattr(
            evidence_module,
            name,
            lambda *a, _real=real, _name=name, **k: (
                names.append(_name) or _real(*a, **k)
            ),
        )
    return names


class ScriptedResearcher(BaseChatModel):
    """A chat model that researches like an agent should, deterministically.

    Each turn reads the last tool answer from the text the model is given,
    never from the artifact, and builds the next call from it: the repository
    id from ``resolve-repo-id``, the path, lines and revision from the first
    evidence record of ``query-repo``, and the citation from ``read-file``.
    """

    symbol: str
    question: str
    #: Called with each tool answer the model reads, e.g. to revoke the key.
    on_answer: Any = None
    system_prompts: list[str] = Field(default_factory=list)
    bound_tools: list[str] = Field(default_factory=list)
    #: Each bound tool's argument schema, as the model is shown it.
    schemas: dict[str, Any] = Field(default_factory=dict)

    @property
    def _llm_type(self) -> str:
        return "scripted-researcher"

    def bind_tools(self, tools, **kwargs):
        for tool in tools:
            self.bound_tools.append(tool.name)
            self.schemas[tool.name] = tool.tool_call_schema
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=self._next(messages))])

    def _next(self, messages) -> AIMessage:
        if isinstance(messages[0], SystemMessage):
            self.system_prompts.append(messages[0].text)
        answers = [m for m in messages if isinstance(m, ToolMessage)]
        if not answers:
            return call("resolve-repo-id", query=self.question)
        last = answers[-1]
        answer = json.loads(last.text)
        if self.on_answer:
            self.on_answer(last.name, answer)
        if last.name == "resolve-repo-id":
            return call(
                "query-repo",
                repo_id=answer["repositories"][0]["repo_id"],
                query=self.question,
                symbol=self.symbol,
                intent="definition",
            )
        if last.name == "query-repo":
            record = answer["evidence"][0]
            return call(
                "read-file",
                file_path=record["path"],
                offset=record["start_line"] - 1,
                limit=record["end_line"] - record["start_line"] + 1,
                expected_revision=answer["revision"],
            )
        return AIMessage(
            content=f"{answer['path']}:{answer['start_line']}-{answer['end_line']}"
            f"@{answer['revision']}"
        )


def call(name: str, id: str | None = None, **args) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": name,
                "args": args,
                "id": id or f"call-{name}",
                "type": "tool_call",
            }
        ],
    )


def a_researcher(fresh, **kwargs) -> ScriptedResearcher:
    return ScriptedResearcher(
        symbol=fresh.symbol,
        question=f"Where is {fresh.symbol} declared? Use juena.",
        **kwargs,
    )


async def ask(fresh, model, key=None):
    return await agent_module.ask(
        model.question, model=model, url=fresh.url, key=key or fresh.key
    )


async def test_the_agent_cites_the_declaration_from_evidence_it_was_given(fresh):
    model = a_researcher(fresh)

    messages = await ask(fresh, model)

    answers = [m for m in messages if isinstance(m, ToolMessage)]
    assert set(model.bound_tools) == TOOLS
    assert [m.name for m in answers] == ["resolve-repo-id", "query-repo", "read-file"]
    for answer in answers:
        # What the model reads and what an application reads are the same answer.
        assert answer.status == "success"
        assert json.loads(answer.text) == answer.artifact["structured_content"]

    declared = next(
        number
        for number, line in enumerate(fresh.lines, start=1)
        if line.startswith(f"def {fresh.symbol}(")
    )
    path = f"/repos/{fresh.repo_id}/{fresh.file}"
    assert messages[-1].text == (
        f"{path}:{declared}-{len(fresh.lines)}@{fresh.revision}"
    )

    # The lines read are the file at the indexed commit, numbered as cited.
    read = json.loads(answers[-1].text)
    committed = git(fresh.clone, "show", f"{fresh.revision}:{fresh.file}").splitlines()
    assert read["content"].split("\n") == [
        f"{number:6d}\t{committed[number - 1]}"
        for number in range(declared, len(fresh.lines) + 1)
    ]


async def test_the_server_instructions_reach_the_model(fresh):
    model = a_researcher(fresh)

    await ask(fresh, model)

    assert model.system_prompts
    for prompt in model.system_prompts:
        assert prompt.startswith(agent_module.SYSTEM_PROMPT)
        assert '"use juena"' in prompt


async def test_one_connection_serves_the_whole_run(fresh):
    await ask(fresh, a_researcher(fresh))

    # Every HTTP request is checked once: connecting, discovery, three calls.
    # The step 4 review counted 11 for an adapter closed after discovery.
    assert len(fresh.checked) <= 5


async def test_a_revoked_key_gets_no_tools_and_no_key_in_the_error(fresh):
    from juena_rag.store.keys import revoke_key

    revoke_key(fresh.database, fresh.key_id)
    fresh.database.commit()
    model = a_researcher(fresh)

    with pytest.raises(agent_module.CodesMCPUnavailable) as failed:
        await ask(fresh, model)

    assert model.bound_tools == []
    assert fresh.key not in str(failed.value)
    assert failed.value.__cause__ is None and failed.value.__suppress_context__


async def test_a_key_revoked_mid_run_ends_it_with_a_401_and_no_more_work(fresh, ran):
    from juena_rag.store.keys import revoke_key

    def revoke_after_the_list(tool, answer):
        if tool == "resolve-repo-id":
            revoke_key(fresh.database, fresh.key_id)
            fresh.database.commit()

    model = a_researcher(fresh, on_answer=revoke_after_the_list)

    with pytest.raises(Exception) as failed:
        await ask(fresh, model)

    assert not isinstance(failed.value, agent_module.CodesMCPUnavailable)
    # The client reports the 401 as a generic MCP error with no status, so the
    # refusal is read where it happened: the key check after the revocation
    # failed, and a failed check is a 401 (test_codes_mcp proves that part).
    from mcp.shared.exceptions import MCPError

    assert isinstance(failed.value, MCPError)
    assert fresh.checked[-1] is False
    assert True in fresh.checked
    # resolve ran before the revocation, so the counter does see server work.
    assert ran == ["resolve_repo_id"]


async def test_the_tools_show_the_model_their_arguments(fresh):
    model = a_researcher(fresh)

    await ask(fresh, model)

    schemas = model.schemas
    assert set(schemas) == TOOLS
    for schema in schemas.values():
        assert schema["additionalProperties"] is False
    assert set(schemas["resolve-repo-id"]["properties"]) == {"query", "name"}
    assert "required" not in schemas["resolve-repo-id"]
    query = schemas["query-repo"]
    assert set(query["properties"]) == {"repo_id", "query", "symbol", "intent"}
    assert query["required"] == ["repo_id", "query"]
    assert query["properties"]["intent"]["enum"] == [
        "auto",
        "definition",
        "calls",
        "documentation",
    ]
    assert query["properties"]["intent"]["default"] == "auto"
    read = schemas["read-file"]
    assert set(read["properties"]) == {
        "file_path",
        "offset",
        "limit",
        "expected_revision",
    }
    assert read["required"] == ["file_path"]
    search = schemas["search-text"]
    assert set(search["properties"]) == {"repo_id", "text", "path_glob"}
    assert search["required"] == ["repo_id", "text"]


async def test_a_url_carrying_a_key_stays_out_of_the_error():
    secret = "juena_k_SYNTHETIC0123456789"
    model = ScriptedResearcher(symbol="x", question="q")

    with pytest.raises(agent_module.CodesMCPUnavailable) as failed:
        await agent_module.ask(
            "q",
            model=model,
            url=f"http://127.0.0.1:1/codes-mcp?key={secret}",
            key=secret,
        )

    assert str(failed.value) == agent_module.UNAVAILABLE
    assert secret not in str(failed.value)


class EndlessResearcher(ScriptedResearcher):
    """Never answers: asks for the repository list again, every turn."""

    def _next(self, messages) -> AIMessage:
        turn = sum(isinstance(m, AIMessage) for m in messages)
        return call("resolve-repo-id", query=f"turn {turn}", id=f"call-{turn}")


async def test_a_model_that_never_answers_fails_the_run(fresh, ran, capsys):
    model = EndlessResearcher(symbol="x", question="q")

    code = await agent_module._ask_each(
        ["q"], model=model, url=fresh.url, key=fresh.key
    )

    assert code == 1
    output = capsys.readouterr()
    assert f"used its {agent_module.MODEL_CALL_LIMIT} calls" in output.err
    # Every model call but the last asked for a tool; only the tool budget ran.
    assert ran == ["resolve_repo_id"] * agent_module.TOOL_CALL_LIMIT
    assert "->" not in output.out


def test_several_questions_share_one_event_loop(
    fresh, tmp_path, monkeypatch, caplog, capsys
):
    """main() with the real ChatOpenAI client, against a fake Blablador.

    One ``asyncio.run`` per question broke from the second question on: the
    client's connections stay on the loop that opened them.
    """
    from starlette.applications import Starlette
    from starlette.requests import Request
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    requests: list[str] = []

    async def completions(request: Request):
        assert (await request.json())["model"] == "alias-glimmer"
        requests.append(
            json.dumps(dict(request.headers)) + (await request.body()).decode()
        )
        return JSONResponse(
            {
                "id": f"chat-{len(requests)}",
                "object": "chat.completion",
                "created": 0,
                "model": "alias-glimmer",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": f"ANSWER-{len(requests)}",
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            }
        )

    fake = Starlette(
        routes=[Route("/v1/chat/completions", completions, methods=["POST"])]
    )
    caplog.set_level("DEBUG")
    with serving(fake) as blablador:
        for name in (
            "JUENA_MCP_URL",
            "JUENA_MCP_KEY",
            "BLABLADOR_API_KEY",
            "BLABLADOR_BASE_URL",
        ):
            monkeypatch.setenv(name, "")
            monkeypatch.delenv(name)
        (tmp_path / ".env").write_text(
            f"JUENA_MCP_URL={fresh.url}\n"
            f"JUENA_MCP_KEY={fresh.key}\n"
            "BLABLADOR_API_KEY=fake-blablador-key\n"
            f"BLABLADOR_BASE_URL={blablador}/v1\n"
        )
        monkeypatch.chdir(tmp_path)

        code = agent_module.main([])

    output = capsys.readouterr()
    assert code == 0, output.err
    assert len(requests) == len(agent_module.PROMPTS)
    for number in range(1, len(agent_module.PROMPTS) + 1):
        assert f"ANSWER-{number}" in output.out
    # The personal key goes to codes-mcp alone: not to the model, not to output.
    assert fresh.key not in "".join(requests)
    assert fresh.key not in output.out + output.err + caplog.text


@pytest.mark.parametrize(
    ("exported", "argv", "expected"),
    [
        ({}, [], "http://from-dotenv/codes-mcp"),
        (
            {"JUENA_MCP_URL": "http://from-env/codes-mcp"},
            [],
            "http://from-env/codes-mcp",
        ),
        (
            {"JUENA_MCP_URL": "http://from-env/codes-mcp"},
            ["--url", "http://from-cli/codes-mcp"],
            "http://from-cli/codes-mcp",
        ),
    ],
)
def test_the_url_comes_from_the_command_line_then_environment_then_dotenv(
    tmp_path, monkeypatch, exported, argv, expected
):
    for name in ("JUENA_MCP_URL", "JUENA_MCP_KEY"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    for name, value in exported.items():
        monkeypatch.setenv(name, value)
    (tmp_path / ".env").write_text(
        "JUENA_MCP_URL=http://from-dotenv/codes-mcp\nJUENA_MCP_KEY=juena_k_dotenv\n"
    )
    monkeypatch.chdir(tmp_path)

    arguments = agent_module.parse_arguments(argv)

    assert arguments.url == expected
    # Resolved on its own: the key still comes from .env, whatever wins the URL.
    assert agent_module.os.environ["JUENA_MCP_KEY"] == "juena_k_dotenv"
