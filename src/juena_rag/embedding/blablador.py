"""The embedding client for Blablador, the Helmholtz-hosted inference API.

Blablador speaks the OpenAI API, so this is the official ``openai`` client
pointed at a different address, which brings the SDK's retry rules with it.
Needs the ``[embed]`` extra, so installing the schema alone never brings an
HTTP stack.
"""

import os
from functools import cached_property
from typing import Any

from juena_rag.embedding.base import (
    DEFAULT_MAX_BATCH_TEXTS,
    EmbeddingMetadata,
    check_width,
    take_in_order,
)

try:
    import anyio
    from openai import AsyncOpenAI, DefaultAsyncHttpxClient, OpenAI, Timeout
except ImportError:  # pragma: no cover - depends on the install, not the code
    raise ImportError(
        "the Blablador client needs the `openai` package, which is not "
        "installed. Either `pip install 'juena-rag[embed]'`, or import only "
        "`juena_rag.embedding`, which has no network dependency."
    ) from None

DEFAULT_BASE_URL = "https://api.blablador.fz-juelich.de/v1"

#: Used verbatim in the request and in the ``embedding_model`` column.
#: ``/v1/models`` also reports the underlying weights (``Qwen/Qwen3-Embedding-8B``);
#: that name is not used, so one model has only one name.
DEFAULT_MODEL = "alias-qwen3-8b-embeddings"

#: How many numbers this model returns. Fixed: the endpoint rejects a
#: ``dimensions`` parameter.
DEFAULT_DIMENSION = 4096

#: What the endpoint reports as ``max_model_len``. Published for callers to size
#: their chunks against; nothing here enforces it.
DEFAULT_MAX_INPUT_TOKENS = 8192

#: How much of a cancellable request's time connecting may take. It applies twice,
#: to the TCP connection and again to the TLS handshake, so below half it usually
#: fails with an error of its own before the caller cancels.
_CONNECT_SHARE = 0.4


async def _close_if_handshake_fails(request: Any) -> None:
    """Have a request's connection closed if its TLS handshake is cancelled.

    A request hook for the HTTP client. httpcore closes a connection whose handshake
    raises an error, but not one that is cancelled: its socket would stay open, even
    after the client is closed. The client's ``trace`` extension reports both. Direct
    connections only: through an HTTP proxy, a cancelled handshake is not cleaned up.
    """
    connection: Any = None

    async def trace(event: str, info: dict[str, Any]) -> None:
        nonlocal connection
        if event == "connection.connect_tcp.complete":
            connection = info["return_value"]
        elif event == "connection.start_tls.failed":
            with anyio.CancelScope(shield=True):
                await connection.aclose()

    request.extensions["trace"] = trace


class BlabladorEmbedder:
    """Embed text against Blablador, in batches, in order, at the right width.

    Every setting is a keyword argument with a default; :meth:`from_env` fills
    them from the environment for a deployment.
    """

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        dimension: int = DEFAULT_DIMENSION,
        max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS,
        max_batch_texts: int = DEFAULT_MAX_BATCH_TEXTS,
        query_instruction: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
        client: Any | None = None,
    ) -> None:
        """Initialize the embedder.

        Args:
            api_key: The Blablador API key.
            base_url: The API's address.
            model: The model name, sent with every request and stored on every
                chunk.
            dimension: How many numbers one vector has.
            max_input_tokens: The longest input the model accepts, in tokens.
                Published for callers; not enforced here.
            max_batch_texts: How many texts go in one request. Only about round
                trips: each text is sent whole either way.
            query_instruction: What the question is for, if queries should be
                wrapped as ``Instruct: {task}\\nQuery: {text}``. None (the
                default) sends queries as they are. Only queries are affected,
                so it can be turned on later without embedding the corpus again.
            timeout: Seconds each wait on the network may take: to connect, and
                for each piece of the response. Not a limit on the whole request,
                which a slow response can exceed; for that, cancel
                :meth:`embed_query_async`.
            max_retries: How many times a retryable failure is tried again, with
                backoff. The SDK retries connection errors, 408, 409, 429 and
                5xx, and never a 400.
            client: An already-built client, for tests. Anything with
                ``.embeddings.create(input=…, model=…)`` will do. None means
                build an ``OpenAI`` client from the settings above.
        """
        self.metadata = EmbeddingMetadata(
            model=model,
            dimension=dimension,
            max_input_tokens=max_input_tokens,
        )
        self.max_batch_texts = max_batch_texts
        self.query_instruction = query_instruction
        self._settings: dict[str, Any] = {
            "api_key": api_key,
            "base_url": base_url,
            "timeout": timeout,
            "max_retries": max_retries,
        }
        self._client = client or OpenAI(**self._settings)

    @classmethod
    def from_env(cls, **overrides: Any) -> "BlabladorEmbedder":
        """Build from the ``BLABLADOR_*`` environment variables.

        ``BLABLADOR_API_KEY`` is required; everything else falls back to the
        defaults at the top of this module.

        Args:
            **overrides: Settings that win over the environment.

        Returns:
            The embedder.

        Raises:
            ValueError: If ``BLABLADOR_API_KEY`` is not set, or a dimension or
                token limit is not a whole number.
        """
        api_key = os.getenv("BLABLADOR_API_KEY", "").strip()
        if not api_key and "api_key" not in overrides:
            raise ValueError(
                "BLABLADOR_API_KEY is not set. It is the only value with no "
                "default, because there is no sensible one."
            )

        settings: dict[str, Any] = {"api_key": api_key}
        base_url = os.getenv("BLABLADOR_BASE_URL", "").strip()
        if base_url:
            settings["base_url"] = base_url
        model = os.getenv("BLABLADOR_EMBEDDING_MODEL", "").strip()
        if model:
            settings["model"] = model
        for name, variable in (
            ("dimension", "BLABLADOR_EMBEDDING_DIMENSION"),
            ("max_input_tokens", "BLABLADOR_EMBEDDING_MAX_INPUT_TOKENS"),
        ):
            raw = os.getenv(variable, "").strip()
            if not raw:
                continue
            if not raw.isdigit():
                raise ValueError(f"{variable} must be a whole number, not {raw!r}")
            settings[name] = int(raw)

        settings.update(overrides)
        return cls(**settings)

    # ----------------------------------------------------------------------- #
    # The two calls
    # ----------------------------------------------------------------------- #

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed chunks on the way into the table, a batch at a time.

        Each request carries up to ``max_batch_texts`` whole texts; no text is
        ever cut to make a batch fit.

        Args:
            texts: The texts to embed.

        Returns:
            One vector per text, in the order given.

        Raises:
            MisalignedResponseError: If a response does not carry one vector per
                text.
            DimensionMismatchError: If a vector is not the configured width.
        """
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.max_batch_texts):
            vectors.extend(self._embed(texts[start : start + self.max_batch_texts]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed one question, wrapped as an instruction if one is configured.

        Args:
            text: The question.

        Returns:
            The question's vector.

        Raises:
            MisalignedResponseError: If the response does not carry exactly one
                vector.
            DimensionMismatchError: If the vector is not the configured width.
        """
        return self._embed([self._question(text)])[0]

    async def embed_query_async(self, text: str, within: float) -> list[float]:
        """:meth:`embed_query` on an event loop, so that it can be cancelled.

        Cancelling closes the connection and leaves nothing running, which makes
        it the way to limit the whole request. Its connections are kept open for
        the next question and belong to the event loop it first ran on: use it on
        one loop, and :meth:`aclose` it there.

        Args:
            text: The question.
            within: Seconds until the caller cancels. Connecting gives up sooner by
                itself.

        Returns:
            The question's vector.

        Raises:
            MisalignedResponseError: If the response does not carry exactly one
                vector.
            DimensionMismatchError: If the vector is not the configured width.
        """
        timeout = self._settings["timeout"]
        response = await self._async_client.embeddings.create(
            input=[self._question(text)],
            model=self.metadata.model,
            timeout=Timeout(timeout, connect=min(timeout, within * _CONNECT_SHARE)),
        )
        return self._vectors(response, 1)[0]

    @cached_property
    def _async_client(self) -> AsyncOpenAI:
        http = DefaultAsyncHttpxClient(
            event_hooks={"request": [_close_if_handshake_fails]}
        )
        return AsyncOpenAI(**self._settings, http_client=http)

    async def aclose(self) -> None:
        """Close what :meth:`embed_query_async` opened, if anything.

        Left to the garbage collector, it would be closed from whichever loop runs
        then, and fail there. The embedder stays usable.
        """
        client = self.__dict__.pop("_async_client", None)
        if client is not None:
            await client.close()

    def _question(self, text: str) -> str:
        if self.query_instruction:
            return f"Instruct: {self.query_instruction}\nQuery: {text}"
        return text

    def _embed(self, block: list[str]) -> list[list[float]]:
        """One request.

        ``dimensions`` is never passed: this endpoint rejects it outright, since
        the model behind the alias is not served with shortening enabled.
        """
        response = self._client.embeddings.create(
            input=block,
            model=self.metadata.model,
        )
        return self._vectors(response, len(block))

    def _vectors(self, response: Any, count: int) -> list[list[float]]:
        """A response's vectors, back in input order and checked for width."""
        vectors = take_in_order(
            [(item.index, list(item.embedding)) for item in response.data],
            count,
        )
        check_width(vectors, self.metadata.dimension)
        return vectors
