# An agent on codes-mcp

A LangChain agent that answers questions about JCNS code through codes-mcp, the
MCP endpoint juena-rag serves at `/codes-mcp`. It is the example for anyone who
wants their own agent, not Claude Code, to use JüNA's code: [`agent.py`](agent.py)
connects with a personal key, discovers the three tools, puts the server's
instructions into its prompt and answers with citations.

It runs the stack juena-core runs: `langchain.mcp`'s `MCPAdapter`, `create_agent`,
and a Blablador model through its OpenAI-compatible API, at the versions juena-core
locks. None of it is part of the juena-rag package, which serves MCP and depends on
no agent framework. It lives in the `agent-demo` dependency group.

## Running it

You need a running service with codes-mcp on (the main README's "Serve the code
repositories to agents"), a key, and Blablador:

```bash
uv run --extra store juena-rag keys issue --owner anna --name "agent demo"
```

Put the printed key in `.env` as `JUENA_MCP_KEY`, beside `BLABLADOR_API_KEY`. Then:

```bash
uv run --group agent-demo python use-cases/codes-mcp/agent.py \
    "Where is the sphere function defined in jscatter's bodies.py? Use juena."
```

It prints each tool call, a one-line summary of each answer and the reply.
`JUENA_MCP_URL` or `--url` points it at another service (default
`http://127.0.0.1:8000/codes-mcp`), and `--model` picks another Blablador model
(default `alias-glimmer`, Muse Glimmer 1.5 30B). Settings are resolved
independently. Command-line options take precedence over environment variables,
which take precedence over a `.env` in the current folder or above it. Check that
the selected endpoint is the intended destination for your personal key.

With no question it asks three prompts, to see whether the server's instructions
steer the model, since its own prompt names no tool:

1. an explicit "use juena" request;
2. a question about an indexed repository, without the phrase;
3. an unrelated question, where the tools should stay unused.

## What the agent does

- **One connection for the run.** The agent is built and run inside the
  `async with MCPAdapter(...)` block: 5 HTTP requests for a three-tool answer,
  against 11 when the adapter closes after discovery and each tool reconnects.
- **The server's instructions in its prompt.** `create_agent` does not add them, so
  `build_agent` appends `adapter.client.instructions` to the system prompt. That is
  where "use juena", "cite path, lines and revision" and how to recover from
  `retry` come from.
- **A budget.** At most 6 tool calls (further calls are refused, so the model still
  writes its reply) and 8 model calls. A model that uses all 8 without answering fails
  the run with exit code 1, so it cannot pass for an answer. Low reasoning effort and
  no automatic retries.
- **The key stays out of output.** A failure to connect prints a fixed message,
  without the URL; a failure during the run prints only the error's type. The key
  goes to codes-mcp alone, never to the model.

## What it does not need

LangChain is one way in. The plain MCP Python SDK connects the same way, and the
step 4 review checked it on both protocol versions. Claude Code needs only
`claude mcp add` (see the main README).

## Tested

`tests/test_codes_mcp_agent.py` runs this module unchanged against the whole
service on a loopback port, with a scripted chat model that builds each call from
the previous answer as the model sees it. One test runs `main()` with the real
OpenAI client against a fake Blablador, so it needs no network:

```bash
uv run --all-extras --group agent-demo pytest tests/test_codes_mcp_agent.py
```
