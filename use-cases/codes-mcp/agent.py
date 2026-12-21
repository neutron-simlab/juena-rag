"""A LangChain agent that answers questions about JCNS code through codes-mcp.

    uv run --group agent-demo python use-cases/codes-mcp/agent.py \\
        "Where is the sphere function defined in jscatter's bodies.py? Use juena."

With no question it asks three prompts that show whether the server's
instructions steer the model: an explicit "use juena", a repository question
without the phrase, and an unrelated question that should use no tool.

Needs a running ``juena-rag serve`` with codes-mcp on, a key from
``juena-rag keys issue`` in ``JUENA_MCP_KEY``, and ``BLABLADOR_API_KEY`` for
the model. ``JUENA_MCP_URL`` defaults to a local service. Each setting is
resolved on its own: the command line over the environment, the environment
over a ``.env`` in the current folder or above it. Check that the endpoint
chosen is meant to receive your personal key.

How the installed ``langchain.mcp`` behaves (LangChain 1.4.9, FastMCP 4.2.10),
checked rather than assumed:

- The target is FastMCP's ``{"mcpServers": {...}}`` config. A server's
  ``auth`` string is sent as ``Authorization: Bearer``, and the tools of a
  single server keep their own names.
- A tool's answer reaches the model as text, the answer's JSON. The same
  answer rides on the ``ToolMessage`` as ``artifact["structured_content"]``,
  which the model does not see.
- The server's instructions are on ``adapter.client.instructions`` while
  connected. ``create_agent`` does not put them in the prompt, so
  :func:`build_agent` does.
- Tools are called inside the adapter's block, so one connection serves the
  whole run: the step 4 review measured 5 HTTP requests against 11 for an
  adapter closed after discovery.
- A tool that answers with an error reaches the model as a ``ToolMessage``
  with ``status="error"``, which it can act on. An HTTP failure ends the run
  instead: a key revoked mid-run gets 401 from the server, which the client
  raises as ``MCPError(-32603, "Server returned an error response")``, with
  no status in it.

Errors from the connection are never printed, nor is the URL: they can carry
the request, and the request carries the key.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from typing import Any

__all__ = [
    "PROMPTS",
    "SYSTEM_PROMPT",
    "CodesMCPUnavailable",
    "ask",
    "blablador_model",
    "build_agent",
    "connection",
    "main",
    "parse_arguments",
]

#: The name the server is registered under, as in ``claude mcp add ... juena``.
SERVER_NAME = "juena"

DEFAULT_URL = "http://127.0.0.1:8000/codes-mcp"
DEFAULT_MODEL = "alias-fast"
#: Blablador's endpoint, as juena-rag's embedder uses it.
DEFAULT_BLABLADOR_URL = "https://api.blablador.fz-juelich.de/v1"

#: Model calls per question. A full answer takes four (three tool calls and the
#: reply); the rest is room for a second query or read. Fails the run when spent,
#: so a run that never answered cannot pass for one that did.
MODEL_CALL_LIMIT = 8
#: Tool calls per question: list, query, read, and three more for a follow-up.
#: Refuses further calls when spent, so the model still writes its reply.
TOOL_CALL_LIMIT = 6

#: Names no tool on purpose: whether the server's instructions alone steer the
#: model is what the live prompts are for.
SYSTEM_PROMPT = """\
You answer a researcher's questions about scientific software. Be brief. When
you used evidence, cite each file as path:start-end@revision. When something
could not be established, say so; do not guess.
"""

#: The step 4 review's three live prompts.
PROMPTS = (
    "Where is the sphere function defined in jscatter's bodies.py? Use juena.",
    (
        "Which function in jscatter computes the form factor of a sphere, and what "
        "are its parameters?"
    ),
    "What is the capital of France?",
)


class CodesMCPUnavailable(RuntimeError):
    """codes-mcp could not be reached, or refused the key."""


#: Fixed, without the URL: a key pasted into the URL must not reach the output.
UNAVAILABLE = "codes-mcp could not be reached or refused the key."


def connection(url: str, key: str) -> dict[str, Any]:
    """The ``MCPAdapter`` target for codes-mcp at ``url``, with a personal key.

    Args:
        url: The endpoint, e.g. ``http://127.0.0.1:8000/codes-mcp``.
        key: A key from ``juena-rag keys issue``.

    Returns:
        FastMCP's ``{"mcpServers": {...}}`` config with one server.
    """
    return {"mcpServers": {SERVER_NAME: {"url": url, "auth": key}}}


def build_agent(model: Any, tools: list[Any], instructions: str | None) -> Any:
    """An agent over codes-mcp's tools, with the server's instructions in its prompt.

    Args:
        model: A LangChain chat model that can call tools.
        tools: The tools ``MCPAdapter.list_tools`` discovered.
        instructions: The server's instructions, or None if it sent none.

    Returns:
        The compiled agent graph.
    """
    from langchain.agents import create_agent
    from langchain.agents.middleware import (
        ModelCallLimitMiddleware,
        ToolCallLimitMiddleware,
    )

    prompt = SYSTEM_PROMPT
    if instructions:
        prompt += (
            f"\nInstructions from the {SERVER_NAME} tools' server:\n{instructions}"
        )
    # list[Any], as juena-core's specialist runtime: each middleware has its own
    # state type, which the checker cannot unify in one list.
    middleware: list[Any] = [
        ModelCallLimitMiddleware(run_limit=MODEL_CALL_LIMIT, exit_behavior="error"),
        ToolCallLimitMiddleware(run_limit=TOOL_CALL_LIMIT, exit_behavior="continue"),
    ]
    return create_agent(
        model=model, tools=tools, system_prompt=prompt, middleware=middleware
    )


async def ask(question: str, *, model: Any, url: str, key: str) -> list[Any]:
    """Answer ``question`` with codes-mcp's tools, one connection for the run.

    Args:
        question: What the researcher asks.
        model: A chat model, e.g. from :func:`blablador_model`.
        url: The codes-mcp endpoint.
        key: A personal key.

    Returns:
        The run's messages, ending with the model's answer.

    Raises:
        CodesMCPUnavailable: The server could not be reached or refused the key
            before the run began. Raised ``from None``: the original, which can
            carry the key, is kept only as the hidden ``__context__``.
        ModelCallLimitExceededError: The model used ``MODEL_CALL_LIMIT`` calls
            without answering.
    """
    from langchain.mcp import MCPAdapter

    connected = False
    try:
        async with MCPAdapter(connection(url, key)) as adapter:
            tools = await adapter.list_tools()
            connected = True
            # One server gives a Client; several would give a ClientGroup,
            # which has no instructions of its own.
            instructions = getattr(adapter.client, "instructions", None)
            agent = build_agent(model, tools, instructions)
            result = await agent.ainvoke({"messages": [("user", question)]})
    except Exception:
        if connected:
            raise
        raise CodesMCPUnavailable(UNAVAILABLE) from None
    return result["messages"]


def blablador_model(name: str = DEFAULT_MODEL) -> Any:
    """A Blablador chat model through its OpenAI-compatible API.

    Low reasoning effort and no SDK retries, as the chatbot calls ``alias-fast``;
    a failed call ends the run rather than repeating silently.

    Args:
        name: A Blablador model or alias.

    Returns:
        The chat model.

    Raises:
        ValueError: ``BLABLADOR_API_KEY`` is not set.
    """
    from langchain_openai import ChatOpenAI
    from pydantic import SecretStr

    key = os.getenv("BLABLADOR_API_KEY", "").strip()
    if not key:
        raise ValueError("BLABLADOR_API_KEY is not set")
    return ChatOpenAI(
        model=name,
        base_url=os.getenv("BLABLADOR_BASE_URL", "").strip() or DEFAULT_BLABLADOR_URL,
        api_key=SecretStr(key),
        temperature=0,
        reasoning_effort="low",
        max_retries=0,
        timeout=120,
    )


def describe(messages: list[Any]) -> str:
    """The run as text: each tool call, a summary of its answer, and the reply.

    Args:
        messages: What :func:`ask` returned.

    Returns:
        One line per tool call and per answer, then the model's reply.
    """
    lines = []
    for message in messages:
        for call in getattr(message, "tool_calls", None) or []:
            lines.append(f"  -> {call['name']} {json.dumps(call['args'])}")
        if message.type == "tool":
            lines.append(f"  <- {message.name}: {_summary(message)}")
    lines.append(messages[-1].text if messages else "")
    return "\n".join(lines)


def _summary(message: Any) -> str:
    """A tool answer in one line: its status and how much evidence it carried."""
    if message.status == "error":
        return f"error: {message.text[:200]}"
    answer = (message.artifact or {}).get("structured_content") or {}
    parts = [f"status={answer.get('status', 'ok')}"]
    for key in ("repositories", "evidence"):
        if key in answer:
            parts.append(f"{key}={len(answer[key])}")
    if "start_line" in answer:
        parts.append(f"lines={answer['start_line']}-{answer['end_line']}")
    if answer.get("truncated"):
        parts.append("truncated")
    return " ".join(parts)


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """The command line, after loading ``.env`` so its settings are the defaults.

    Each setting is resolved on its own: ``.env`` never overrides the
    environment, and ``--url`` overrides both. So an exported ``JUENA_MCP_URL``
    can be paired with a ``JUENA_MCP_KEY`` from ``.env``.

    Args:
        argv: The arguments, without the program name; None reads ``sys.argv``.

    Returns:
        ``question`` (None for the three prompts), ``model`` and ``url``.
    """
    from dotenv import find_dotenv, load_dotenv

    load_dotenv(find_dotenv(usecwd=True))
    parser = argparse.ArgumentParser(
        description="Ask JüNA's code through codes-mcp, with a Blablador model."
    )
    parser.add_argument("question", nargs="?", help="default: the three review prompts")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--url", default=os.getenv("JUENA_MCP_URL", DEFAULT_URL))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Ask one question, or the three review prompts, and print each run.

    Args:
        argv: The arguments, without the program name; None reads ``sys.argv``.

    Returns:
        The exit code: 2 when a setting is missing, 1 when codes-mcp cannot be
        used or a run fails, otherwise 0.
    """
    arguments = parse_arguments(argv)
    key = os.getenv("JUENA_MCP_KEY", "").strip()
    if not key:
        print("JUENA_MCP_KEY is not set: `juena-rag keys issue`", file=sys.stderr)
        return 2
    try:
        model = blablador_model(arguments.model)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2

    questions: list[str] = [arguments.question] if arguments.question else list(PROMPTS)
    return asyncio.run(_ask_each(questions, model=model, url=arguments.url, key=key))


async def _ask_each(questions: list[str], *, model: Any, url: str, key: str) -> int:
    """Ask each question in turn and print its run; the exit code for :func:`main`.

    One event loop for all of them: the model's HTTP client keeps its connections
    on the loop that opened them, so a second ``asyncio.run`` would find them dead.
    """
    from langchain.agents.middleware.model_call_limit import (
        ModelCallLimitExceededError,
    )

    for question in questions:
        print(f"\n? {question}", flush=True)
        try:
            messages = await ask(question, model=model, url=url, key=key)
        except CodesMCPUnavailable as error:
            print(error, file=sys.stderr)
            return 1
        except ModelCallLimitExceededError:
            print(
                f"the model used its {MODEL_CALL_LIMIT} calls without answering",
                file=sys.stderr,
            )
            return 1
        except Exception as error:  # noqa: BLE001 - its message can carry the key
            print(f"the run failed: {type(error).__name__}", file=sys.stderr)
            return 1
        print(describe(messages), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
