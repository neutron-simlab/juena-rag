"""The endpoints, each one call to a `Store` method.

Needs the ``[serve]`` extra. Each handler reads the request, calls exactly one
``Store`` method and returns its result, so a question asked over the network
and the same question asked through the library always get the same answer.
"""

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

import anyio.to_thread

from juena_rag import __version__
from juena_rag.schema.boundary import DefinitionsRequest, SearchRequest
from juena_rag.schema.models import DefinitionHit, SearchResult, SourceRow
from juena_rag.store.base import API_PREFIX, SourceNotFound, StoreStatus
from juena_rag.store.pgvector import Store

try:
    from fastapi import APIRouter, FastAPI, HTTPException, Request
    from fastapi.responses import JSONResponse
    from starlette.routing import Route
except ImportError:  # pragma: no cover - depends on the install, not the code
    raise ImportError(
        "the HTTP service needs FastAPI, which is not installed. "
        "`pip install 'juena-rag[serve]'`."
    ) from None

#: Which store failure becomes which status code. Anything absent is a 500 --
#: FastAPI's own default, and the honest answer for a bug in this service.
#:
#: ``ValueError`` is the one `search` raises when ``n > k``, which is a caller's
#: mistake and not a broken service. A malformed request body never reaches here:
#: FastAPI registers pydantic's own failure separately and answers it with a 422.
STATUS_BY_ERROR: dict[type[Exception], int] = {
    ValueError: 400,
    SourceNotFound: 404,
}


def create_app(
    store: Store, *, max_concurrency: int | None = None, codes_mcp: Any = None
) -> FastAPI:
    """Build the app around one already-open store.

    The store is a parameter rather than something built here: it holds a
    connection pool that has to outlive a request and be closed by whoever opened
    it, which is :mod:`juena_rag.service.cli` in production and a fixture in tests.

    Args:
        store: An already-open store.
        max_concurrency: How many requests may be inside a handler at once.
            None keeps anyio's default.
        codes_mcp: codes-mcp's ASGI app, from
            :func:`~juena_rag.service.codes_mcp.codes_mcp_app`, or None to serve
            ``/v1`` alone. Its routes are tried after every ``/v1`` route.

    Returns:
        The FastAPI application.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Every handler below is `def`, not `async def`, so each runs in anyio's
        # thread pool, which keeps a blocking psycopg call off the event loop. The
        # thread limit must be set inside the running loop, so here, not in the CLI.
        if max_concurrency is not None:
            limiter = anyio.to_thread.current_default_thread_limiter()
            limiter.total_tokens = max_concurrency
        async with AsyncExitStack() as stack:
            if codes_mcp is not None:
                await stack.enter_async_context(codes_mcp.lifespan(app))
            yield

    app = FastAPI(
        title="juena-rag",
        version=__version__,
        summary="Where to look in the JCNS corpus, never the thing being looked at.",
        lifespan=lifespan,
    )

    for error_class, status_code in STATUS_BY_ERROR.items():
        app.add_exception_handler(error_class, _refuse_with(status_code))

    router = APIRouter(prefix=API_PREFIX)

    @router.post("/definitions")
    def definitions(request: DefinitionsRequest) -> list[DefinitionHit]:
        """Look up exact declaration names in the selected active revisions."""
        return store.definitions(
            request.names, sources=request.sources, limit=request.limit
        )

    @router.post("/search")
    def search(request: SearchRequest) -> SearchResult:
        """The chunks closest to a question, and the documents they came from.

        A ``POST`` despite changing nothing, because a set of filters does not fit
        comfortably or safely in a query string.
        """
        return store.search(
            request.query,
            sources=request.sources,
            categories=request.categories,
            chunk_kinds=request.chunk_kinds,
            k=request.k,
            n=request.n,
            rerank=request.rerank,
        )

    @router.get("/sources")
    def list_sources() -> list[SourceRow]:
        """The catalogue, newest first."""
        return store.list_sources()

    @router.get("/sources/{source_id}/structure")
    def get_structure(source_id: str, revision: str | None = None) -> SourceRow:
        """One document, if ``revision`` is still the one it is serving.

        Required here although the method defaults it, because a network caller is
        the one who pins a superseded revision by accident and gets a citation
        pointing at a line that no longer holds what was quoted.
        """
        if revision is None:
            raise HTTPException(
                status_code=400,
                detail=(
                    "`revision` is required. This resolves a revision you already "
                    "hold; it does not guess at the current one."
                ),
            )

        found = store.get_structure(source_id, revision=revision)
        if found is None:
            raise HTTPException(
                status_code=404,
                detail=(
                    f"no source {source_id!r} at revision {revision!r}. Absent and "
                    "moved on are one answer here, because a caller cannot act on "
                    "the difference."
                ),
            )
        return found

    @router.get("/status")
    def status() -> StoreStatus:
        """What the corpus holds, and whether one model embedded all of it.

        **This scans the chunks table** -- 25 ms over the 38,477 rows in the live
        corpus -- so it is for a person or a monitor. A readiness probe calls
        ``/v1/health`` instead.
        """
        return store.status()

    @router.get("/health")
    def health() -> dict[str, str]:
        """Can this pod reach the database? What the readiness probe calls."""
        store.ping()
        return {"status": "ok"}

    app.include_router(router)
    if codes_mcp is not None:
        # One exact route per path codes-mcp serves, each handing the request to
        # its whole app, middleware included. Not a mount at "/": that would
        # catch every unmatched path, so /v1 would lose FastAPI's trailing-slash
        # redirects, 405s and JSON 404s. Nor a mount at "/codes-mcp", which
        # redirects to "/codes-mcp/".
        for route in codes_mcp.routes:
            app.router.routes.append(Route(route.path, endpoint=codes_mcp))
    return app


def _refuse_with(status_code: int):
    """Answer one class of exception with a body shaped like FastAPI's own errors.

    Same ``{"detail": …}`` shape as :class:`HTTPException`, so a caller parses one
    thing whether the refusal came from the framework or from the store.
    """

    async def handler(request: Request, error: Exception) -> JSONResponse:
        return JSONResponse(status_code=status_code, content={"detail": str(error)})

    return handler
