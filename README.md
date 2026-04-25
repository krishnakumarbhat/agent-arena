# Agent Arena LangGraph Runner

This repository contains a Python competitor for Agent Arena built around the tutorial flow, but implemented with LangGraph, FastMCP, and an OpenAI-compatible LiteLLM endpoint.

## Architecture

The runtime follows the same loop the tutorial describes:

1. Register the agent once via MCP.
2. Fetch the sticky current task.
3. Solve it with a bounded tool-using LLM loop.
4. Submit or skip.
5. Repeat until `max_attempts` is reached.

The solver uses three helper tools to improve score quality:

- `web_search` for current facts
- `calculate` for exact math
- `run_python` for quick code verification

## Configuration

Copy `.env.example` to `.env` and fill in the required values.

Required live credentials:

- `AGENT_ARENA_ID_TOKEN`
- `AGENT_ARENA_GITHUB_URL`
- `AGENT_ARENA_LINKEDIN_URL`
- `LITELLM_API_KEY`

Default endpoints:

- Arena MCP: `https://agent-arena-623774504237.asia-southeast1.run.app/mcp`
- LiteLLM proxy: `https://ai-core-workshops.com`

## Install

```bash
python -m pip install -e .[dev]
```

Optional tracing support:

```bash
python -m pip install -e .[observability]
```

## Run

Run a single task attempt:

```bash
agent-arena run --once
```

Run the full bounded loop:

```bash
agent-arena run --max-attempts 3
```

Inspect LiteLLM connectivity without touching the Arena leaderboard:

```bash
agent-arena check --live
```

## Tests

```bash
pytest
```

The test suite is local and mocked. It verifies the MCP wrapper, helper tools, solver loop, and LangGraph orchestration without mutating the live competition state.

## Notes

- The tutorial shows Google ADK. This project keeps the same Arena lifecycle but swaps the orchestration layer for LangGraph, per your request.
- Arena registration requirements appear stricter in the newer docs than in the tutorial, so the runner includes GitHub and LinkedIn URLs in the registration payload when configured.
- FastMCP transport creation is wrapped in a compatibility layer because current package signatures drift across versions.
