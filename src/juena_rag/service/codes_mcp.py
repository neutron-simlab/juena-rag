"""codes-mcp: the indexed code repositories over MCP, for institute members' agents.

Needs the ``[serve]`` extra. Four read-only tools -- ``resolve-repo-id``,
``query-repo``, ``search-text`` and ``read-file`` -- answer from
:class:`~juena_rag.store.code.CodeStore`, so nothing but active code sources is
ever reachable, and from git at the indexed commit through
:mod:`juena_rag.repos.evidence`.

Every request carries a personal key (``Authorization: Bearer juena_k_…``),
checked against ``api_keys`` on each HTTP request, so a revoked key stops
working on its next call. What this module adds around the evidence functions:

- a per-key budget of tool calls, charged before any embedding or git work;
- a deadline per request, :data:`CALL_SECONDS` from its arrival: checking the key,
  waiting for a worker thread, the database, git and the embedding all count, and
  each is stopped at it. Not the network's own stalls: a client that sends its
  request slowly is answered once it has, and see :mod:`juena_rag.store.waits`;
- a byte budget per answer, cutting the lowest-ranked part and saying so;
- one log line per call -- key id, tool, outcome, duration -- and never the key;
- error details masked: a caller sees our own refusals, never a stack trace,
  a DSN or a path;
- Host and Origin checked on every request, before the key is looked up.
"""

import json
import logging
import sys
import threading
import time
import traceback
from collections import deque
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from contextvars import ContextVar
from functools import partial
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol, TypeVar

import anyio
import anyio.from_thread
import anyio.to_thread
from pydantic import Field
from starlette.middleware import Middleware
from starlette.responses import PlainTextResponse

from juena_rag.deadline import Deadline, OutOfTime
from juena_rag.repos import evidence
from juena_rag.store.code import CodeStore
from juena_rag.store.keys import KeyRecord

try:
    from fastmcp import FastMCP
    from fastmcp.exceptions import ToolError
    from fastmcp.server.auth import AccessToken, TokenVerifier
    from fastmcp.server.dependencies import get_access_token
except ImportError:  # pragma: no cover - depends on the install, not the code
    raise ImportError(
        "codes-mcp needs FastMCP, which is not installed. "
        "`pip install 'juena-rag[serve]'`."
    ) from None

#: Where codes-mcp is served: an exact route, not a mount, so ``/codes-mcp``
#: answers directly instead of redirecting to ``/codes-mcp/``.
PATH = "/codes-mcp"

#: Serialised bytes of one answer (decision D9 for ``query-repo``).
QUERY_REPO_MAX_BYTES = 16 * 1024
SEARCH_TEXT_MAX_BYTES = 16 * 1024
READ_FILE_MAX_BYTES = 32 * 1024
RESOLVE_MAX_BYTES = 16 * 1024

#: Longest ``name`` that ``resolve-repo-id`` accepts.
MAX_NAME_CHARS = 200

#: When a request is stopped, in seconds from its arrival (decision D11),
#: whatever it is waiting for: a worker thread, the key check, the database, git or
#: the embedding. Calls measured so far take 0.05-1.4 s, and an nginx gateway waits
#: 60 s for an answer by default.
CALL_SECONDS = 20

#: How long embedding one question may take, out of the call's own time, with no
#: retry: when the embedding service stalls, the call fails here and says so.
EMBED_SECONDS = 10

#: How long checking a key may take, out of the request's own time, waiting for a
#: worker thread and a connection included. It takes milliseconds, so past this the
#: database is in trouble and the caller should hear of it soon.
KEY_SECONDS = 3

#: What a caller sees when a call fails for a reason of ours: never the reason.
FAILED = "codes-mcp could not answer this call. Try again later."

#: The 503 body when keys cannot be checked at all, e.g. the database is down.
KEYS_UNAVAILABLE = "codes-mcp cannot check keys right now. Try again later."

logger = logging.getLogger("juena_rag.codes_mcp")

INSTRUCTIONS = """\
JüNA (juena): the JCNS scientific software repositories JüNA indexes, read from git at
the commit they were indexed at.

Use these tools when the user says "use juena" or "use JüNA", or asks how one of these
repositories implements, declares or calls something. Answer from the evidence they
return, and cite its path, lines and revision; do not answer such questions from memory.
Cite a repository file only when it appears in a successful tool result. Check function
signatures and implementation details against the returned source before stating them.
If the evidence is insufficient, say what remains unverified. Never invent a
declaration, call target or citation.

1. resolve-repo-id lists the repositories; pass the name you know, or describe what
   you look for.
2. query-repo gathers evidence from one repository: declarations, direct Python calls,
   or excerpts by meaning. Pass `symbol` only when you know a declaration's exact
   name, such as `Job.step`; a topic word such as `cylinder` belongs in `query`,
   with `symbol` empty. Pass `intent` when you know what you want.
3. search-text finds the lines holding an exact text. Use it for exact strings, error
   messages and occurrences of names or calls; use query-repo for conceptual questions,
   declarations and verified Python call targets. Search only for a text you
   expect verbatim in the code: a topic word such as `cylinder` matches every
   mention, so ask query-repo instead. A text match alone does not establish
   a call relationship. Narrow a search with `path_glob`, a pattern on the path within
   the repository, e.g. `*.py`.
4. read-file opens lines of a file; pass an evidence record's or a match's `path`, its
   `start_line - 1` as `offset`, and the answer's `revision` as `expected_revision`.

Every excerpt is read from git at `revision`. `status: retry` means the index moved:
if read-file returns retry, repeat query-repo or search-text and use the new evidence
and revision; if query-repo or search-text returns retry, repeat it. `truncated: true`
means something was left out.
"""


T = TypeVar("T")

#: The deadline of the request being served, set as it arrives. A context
#: variable: each request runs in a context of its own, which its tasks and
#: worker threads copy.
_request_deadline: ContextVar[Deadline | None] = ContextVar(
    "codes_mcp_deadline", default=None
)


def _deadline() -> Deadline:
    """The current request's deadline; a new one for a call without a request,
    as from an in-memory client."""
    return _request_deadline.get() or Deadline(CALL_SECONDS)


class _DeadlineFromArrival:
    """Starts each request's deadline before anything can keep it waiting."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            _request_deadline.set(Deadline(CALL_SECONDS))
        await self.app(scope, receive, send)


async def _in_worker(deadline: Deadline, work: Callable[..., T], *args: Any) -> T:
    """Run blocking ``work`` in a worker thread, if one is free by the deadline.

    Work that has started is waited for, never abandoned, or its thread would run
    on unseen. It has to stop at the deadline by itself; only what it runs back on
    the event loop is cancelled for it.

    Raises:
        OutOfTime: If no thread was free in time, such a part was cancelled, or the
            result came too late.
    """
    with anyio.move_on_after(deadline.left()):
        result = await anyio.to_thread.run_sync(work, *args)
        deadline.left()  # A result that comes too late is no result.
        return result
    raise OutOfTime("the deadline passed in a queue or on the event loop")


class QuestionEmbedder(Protocol):
    """What codes-mcp embeds questions with, on the event loop: a
    :class:`~juena_rag.embedding.blablador.BlabladorEmbedder` in production."""

    async def embed_query_async(self, text: str, within: float) -> list[float]:
        """The question's vector. Cancelled after ``within`` seconds."""
        ...

    async def aclose(self) -> None:
        """Close its connections, as the service stops."""
        ...


def _embed_from_worker(
    deadline: Deadline, embedder: QuestionEmbedder, question: str
) -> list[float]:
    """Embed a question from a thread of :func:`_in_worker`, for at most
    :data:`EMBED_SECONDS`.

    The request runs on the event loop, where it can be cancelled: that closes its
    connection and frees this thread. A client's own timeout cannot do this, since
    it starts again with every piece of a slow response. At the deadline
    :func:`_in_worker`'s limit cancels it, being the scope it runs in.

    Raises:
        OutOfTime: If the deadline has already passed.
        TimeoutError: If :data:`EMBED_SECONDS` pass first.
    """
    within = min(EMBED_SECONDS, deadline.left())

    async def request() -> list[float]:
        with anyio.fail_after(EMBED_SECONDS):
            return await embedder.embed_query_async(question, within)

    try:
        return anyio.from_thread.run(request)
    except TimeoutError:
        # Raised anew: the log names the line, which would be inside asyncio.
        raise TimeoutError("embedding the question took too long") from None


class KeyCheckUnavailable(Exception):
    """Keys could not be checked; the request gets 503, not 401."""


class _KeysUnavailableAs503:
    """Answers 503 when the key check itself fails, instead of a 500 and a
    traceback. Sits just outside FastMCP's authentication middleware, which
    calls the check before any response has started."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await self.app(scope, receive, send)
        except KeyCheckUnavailable:
            await PlainTextResponse(KEYS_UNAVAILABLE, status_code=503)(
                scope, receive, send
            )


class KeyVerifier(TokenVerifier):
    """Checks a personal key on every HTTP request.

    A wrong, expired or revoked key gets 401. A lookup that fails or takes longer
    than :data:`KEY_SECONDS` -- the database down, say -- gets 503, and its log line names the error's type
    and raising line only, since a database error's message can carry
    connection details.

    Args:
        check: Looks a key up and returns its record, or None for an unknown,
            malformed, expired or revoked key. Blocking: it runs in a worker
            thread, off the event loop, and must stop at the deadline it is given.
    """

    def __init__(self, check: Callable[[str, Deadline], KeyRecord | None]) -> None:
        super().__init__()
        self._check = check

    def get_middleware(self) -> list:
        return [
            Middleware(_DeadlineFromArrival),
            Middleware(_KeysUnavailableAs503),
            *super().get_middleware(),
        ]

    async def verify_token(self, token: str) -> AccessToken | None:
        try:
            deadline = Deadline(min(KEY_SECONDS, _deadline().left()))
            record = await _in_worker(deadline, self._check, token, deadline)
        except Exception as error:  # noqa: BLE001 - logged without its message
            logger.error("codes-mcp key check failed: error=%s", _where(error))
            raise KeyCheckUnavailable from None
        if record is None:
            return None
        return AccessToken(
            # Not the key: this travels with the request, so it holds the id.
            token=f"key:{record.key_id}",
            client_id=record.key_id,
            scopes=[],
            expires_at=int(record.expires_at.timestamp()),
        )


class CallBudget:
    """Tool calls per key in the last minute, kept in this process.

    Args:
        per_minute: How many calls one key may make in any 60 seconds.
        clock: Seconds, for tests; :func:`time.monotonic` by default.
    """

    def __init__(
        self, per_minute: int, clock: Callable[[], float] = time.monotonic
    ) -> None:
        if per_minute < 1:
            raise ValueError("per_minute must be 1 or more")
        self.per_minute = per_minute
        self._clock = clock
        self._calls: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def charge(self, key_id: str) -> float:
        """Count one call, if the key has budget left.

        Returns:
            0 if the call is allowed, else the seconds until it would be.
        """
        now = self._clock()
        with self._lock:
            calls = self._calls.setdefault(key_id, deque())
            while calls and calls[0] <= now - 60:
                calls.popleft()
            if len(calls) >= self.per_minute:
                return calls[0] + 60 - now
            calls.append(now)
            return 0.0


def create_codes_mcp(
    store: CodeStore,
    clones: Path,
    *,
    embedder: QuestionEmbedder,
    check_key: Callable[[str, Deadline], KeyRecord | None],
    budget: CallBudget,
    descriptions: dict[str, str] | None = None,
) -> FastMCP:
    """Build the codes-mcp server.

    Args:
        store: The code-only reader.
        clones: The directory holding one clone per repository id.
        embedder: Embeds the questions, with the model and width of the store's
            vectors. Closed when the service stops.
        check_key: Looks up a key; see :class:`KeyVerifier`.
        budget: The per-key call budget.
        descriptions: A description per repository id, from the deployment's
            ``repositories.yaml``.

    Returns:
        The FastMCP server; serve it with :func:`codes_mcp_app`.
    """
    descriptions = dict(descriptions or {})

    @asynccontextmanager
    async def lifespan(_server: FastMCP) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await embedder.aclose()

    server = FastMCP(
        "codes-mcp",
        INSTRUCTIONS,
        lifespan=lifespan,
        auth=KeyVerifier(check_key),
        # Exceptions other than ToolError reach the caller as a bare
        # "Error calling tool", never with their message.
        mask_error_details=True,
    )

    async def run(tool: str, work: Callable[[CodeStore, Deadline], dict]) -> dict:
        token = get_access_token()
        key_id = token.client_id if token is not None else "-"
        deadline = _deadline()
        outcome, detail = "error", ""
        try:
            wait = budget.charge(key_id)
            if wait:
                outcome = "limited"
                raise ToolError(
                    f"This key has made {budget.per_minute} calls in the last "
                    f"minute; try again in {wait:.0f} s."
                )
            try:
                reader = store.within(
                    deadline, partial(_embed_from_worker, deadline, embedder)
                )
                answer = await _in_worker(deadline, work, reader, deadline)
            except evidence.BadArgument as error:
                # Our own argument checks: written for the caller to read.
                outcome = "refused"
                raise ToolError(str(error)) from None
            except OutOfTime:
                outcome = "timeout"
                raise ToolError(
                    f"codes-mcp stopped this call after {CALL_SECONDS} s. Try it "
                    "again; if it is stopped again, ask for less."
                ) from None
            except Exception as error:  # noqa: BLE001 - masked, never dropped
                # Anything else -- the embedder, the database, a parser -- may
                # carry a DSN, a path or a provider's message. Neither the
                # caller nor the log gets that message: the log gets its type
                # and where it was raised.
                detail = f" error={_where(error)}"
                raise ToolError(FAILED) from None
            outcome = answer.get("status", "ok")
            return answer
        finally:
            logger.log(
                logging.ERROR if detail else logging.INFO,
                "codes-mcp key=%s tool=%s outcome=%s ms=%d%s",
                key_id,
                tool,
                outcome,
                (time.monotonic() - deadline.start) * 1000,
                detail,
            )

    read_only = {"readOnlyHint": True, "openWorldHint": False}

    @server.tool(name="resolve-repo-id", annotations=read_only)
    async def resolve_repo_id(
        query: Annotated[
            str,
            Field(
                max_length=evidence.MAX_QUERY_CHARS,
                description="What you are looking for, in words.",
            ),
        ] = "",
        name: Annotated[
            str,
            Field(
                max_length=MAX_NAME_CHARS,
                description="A repository's name or id, as you know it.",
            ),
        ] = "",
    ) -> dict:
        """List JüNA's indexed code repositories, best matches first. Start here.

        Returns {"repositories": [{"repo_id", "title", "description"}],
        "truncated"}. Matching repositories come first, followed by related
        ones. Check truncated before assuming the catalogue is complete.
        """
        return await run(
            "resolve-repo-id",
            lambda reader, _deadline: fit(
                evidence.resolve_repo_id(
                    reader, query=query, name=name, descriptions=descriptions
                ),
                "repositories",
                RESOLVE_MAX_BYTES,
            ),
        )

    @server.tool(name="query-repo", annotations=read_only)
    async def query_repo(
        repo_id: Annotated[
            str, Field(max_length=200, description="From resolve-repo-id.")
        ],
        query: Annotated[
            str,
            Field(
                max_length=evidence.MAX_QUERY_CHARS,
                description="The question, in words.",
            ),
        ],
        symbol: Annotated[
            str,
            Field(
                max_length=evidence.MAX_SYMBOL_CHARS,
                description="An exact name such as Job.step, or empty. For "
                "intent=calls, the calling function.",
            ),
        ] = "",
        intent: Annotated[
            Literal["auto", "definition", "calls", "documentation"],
            Field(
                description="auto, definition (where is X declared), calls (what "
                "does X call), or documentation.",
            ),
        ] = "auto",
    ) -> dict:
        """Gather checked evidence from one JüNA repository at its indexed commit.

        Returns {"repo_id", "revision", "status", "truncated", "evidence"}.
        status is ok, empty, retry (the index moved: repeat this query), missing_commit
        or unknown_repo. Each evidence record has kind, checked, path,
        start_line, end_line, excerpt and truncated.
        """
        return await run(
            "query-repo",
            lambda reader, deadline: fit(
                evidence.query_repo(
                    reader,
                    clones,
                    repo_id,
                    query,
                    symbol=symbol,
                    intent=intent,
                    deadline=deadline,
                ),
                "evidence",
                QUERY_REPO_MAX_BYTES,
            ),
        )

    @server.tool(name="search-text", annotations=read_only)
    async def search_text(
        repo_id: Annotated[
            str, Field(max_length=200, description="From resolve-repo-id.")
        ],
        text: Annotated[
            str,
            Field(
                max_length=evidence.MAX_TEXT_CHARS,
                description="One line of text, matched exactly, case included.",
            ),
        ],
        path_glob: Annotated[
            str,
            Field(
                max_length=evidence.MAX_GLOB_CHARS,
                description="Only paths, relative to the repository's root, "
                "matching this, e.g. *.py or src/pkg/*; * also matches /. Empty "
                "for all files.",
            ),
        ] = "",
    ) -> dict:
        """Find the lines holding an exact text in one JüNA repository, at its
        indexed commit.

        Returns {"repo_id", "revision", "status", "truncated", "matches"}.
        status is ok, empty, retry (the index moved: repeat this search),
        missing_commit or unknown_repo. Each match has path, start_line,
        end_line, column, excerpt (the line, or part of a long one) and
        truncated. truncated on the answer means matches were left out: narrow
        the search with path_glob.
        """
        return await run(
            "search-text",
            lambda reader, deadline: fit(
                evidence.search_text(
                    reader,
                    clones,
                    repo_id,
                    text,
                    path_glob=path_glob,
                    deadline=deadline,
                ),
                "matches",
                SEARCH_TEXT_MAX_BYTES,
            ),
        )

    @server.tool(name="read-file", annotations=read_only)
    async def read_file(
        file_path: Annotated[
            str,
            Field(
                max_length=evidence.MAX_PATH_CHARS,
                description="/repos/<repo_id>/<path>, as evidence gives it.",
            ),
        ],
        offset: Annotated[
            int, Field(ge=0, description="The first line, counted from 0.")
        ] = 0,
        limit: Annotated[
            int,
            Field(ge=1, le=evidence.MAX_LINES, description="How many lines."),
        ] = 100,
        expected_revision: Annotated[
            str | None,
            Field(
                max_length=64,
                description="The revision your evidence came from; retry if the "
                "index has moved since.",
            ),
        ] = None,
    ) -> dict:
        """Numbered lines of one file in a JüNA repository, at its indexed commit.

        Returns {"path", "revision", "status", "start_line", "end_line",
        "total_lines", "truncated", "content"}. status is ok, retry (the
        index moved: repeat query-repo or search-text and use its new evidence
        and revision), not_found, too_large, out_of_range, missing_commit or
        unknown_repo.
        """
        return await run(
            "read-file",
            lambda reader, deadline: fit_lines(
                evidence.read_file(
                    reader,
                    clones,
                    file_path,
                    offset=offset,
                    limit=limit,
                    expected_revision=expected_revision,
                    deadline=deadline,
                ),
                READ_FILE_MAX_BYTES,
            ),
        )

    return server


def codes_mcp_app(
    server: FastMCP,
    *,
    allowed_hosts: Sequence[str] = (),
    allowed_origins: Sequence[str] = (),
) -> Any:
    """The ASGI app serving ``server`` at :data:`PATH`.

    Stateless: each request stands alone, with its key checked again. Answers
    are plain JSON, not event streams.

    Host and Origin are checked strictly, before the key, as the MCP transport
    asks: a Host other than localhost or ``allowed_hosts`` gets 421, and a
    browser Origin other than the request's own, a localhost one or
    ``allowed_origins`` gets 403.

    Args:
        server: From :func:`create_codes_mcp`.
        allowed_hosts: The names clients reach the service by, such as the
            gateway's public name. Patterns like ``*.example.org`` work.
        allowed_origins: Browser origins to trust, such as
            ``https://juena.example.org``. Clients that are not browsers send none.
    """
    return server.http_app(
        path=PATH,
        stateless_http=True,
        json_response=True,
        host_origin_protection=True,
        allowed_hosts=list(allowed_hosts) or None,
        allowed_origins=list(allowed_origins) or None,
    )


def log_calls_to_stderr() -> None:
    """Send the per-call lines to stderr at INFO, once, whatever else is set up.

    uvicorn configures only its own loggers, so without this the lines would
    reach the root logger's WARNING threshold and vanish. Not propagated, so a
    deployment that also configures the root logger gets each line once.
    """
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not any(getattr(h, "_codes_mcp", False) for h in logger.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(levelname)s:     %(message)s"))
        handler._codes_mcp = True  # type: ignore[attr-defined]
        logger.addHandler(handler)


def _where(error: BaseException) -> str:
    """An error's type and the line that raised it, without its message."""
    frames = traceback.extract_tb(error.__traceback__)
    if not frames:
        return type(error).__name__
    last = frames[-1]
    return f"{type(error).__name__}@{Path(last.filename).name}:{last.lineno}"


def _size(answer: dict) -> int:
    return len(json.dumps(answer, ensure_ascii=False).encode("utf-8"))


def fit(answer: dict, key: str, limit: int) -> dict:
    """Keep the highest-ranked items of ``answer[key]`` that fit ``limit``.

    Items are tried in rank order and each one that would overflow is skipped,
    so one oversized record does not take the smaller ones after it along. An
    excerpt is never shortened, which could cut its match out. Sets
    ``truncated`` when anything is left out, and an answer left with no items
    and ``status`` ``ok`` becomes ``empty``.
    """
    if _size(answer) <= limit:
        return answer
    kept: list = []
    trimmed = answer | {key: kept, "truncated": True}
    budget = limit - _size(trimmed)
    for item in answer.get(key) or []:
        # Each further item costs its own JSON and one ", " separator.
        cost = _size(item) + (2 if kept else 0)
        if cost <= budget:
            kept.append(item)
            budget -= cost
    if not kept and trimmed.get("status") == "ok":
        trimmed["status"] = "empty"
    return trimmed


def fit_lines(answer: dict, limit: int) -> dict:
    """Keep the most lines of ``read-file``'s content that fit ``limit``.

    A binary search over how many lines to keep, so a large file is encoded
    about a dozen times, not once per dropped line. At least the first line is
    kept: one line of at most ``MAX_LINE_CHARS`` always fits.
    """
    content = answer.get("content")
    if not content or _size(answer) <= limit:
        return answer
    lines = content.split("\n")

    def keep(count: int) -> dict:
        return answer | {
            "content": "\n".join(lines[:count]),
            "end_line": answer["start_line"] + count - 1,
            "truncated": True,
        }

    low, high = 1, len(lines) - 1  # `low` always fits; `len(lines)` does not.
    while low < high:
        middle = (low + high + 1) // 2
        if _size(keep(middle)) <= limit:
            low = middle
        else:
            high = middle - 1
    return keep(low)
