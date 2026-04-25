from __future__ import annotations

import asyncio
import logging

import typer

from .arena_client import ArenaMCPClient
from .config import Settings
from .graph import ArenaRunner
from .helper_tools import HelperToolbox
from .llm import LiteLLMChatClient
from .solver import TaskSolver

app = typer.Typer(help="LangGraph runner for the Agent Arena MCP competition.")


def _configure_logging(debug: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if debug else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )


def _maybe_enable_tracing(settings: Settings) -> None:
    if not settings.traceloop_api_key:
        return
    try:
        from traceloop.sdk import Traceloop
    except ImportError:
        logging.getLogger(__name__).warning(
            "TRACELOOP_API_KEY is set, but traceloop-sdk is not installed."
        )
        return
    Traceloop.init(api_key=settings.traceloop_api_key)


async def _run_async(settings: Settings, max_attempts: int, auto_continue: bool) -> None:
    arena_client = ArenaMCPClient(settings)
    tools = HelperToolbox(settings)
    chat_client = LiteLLMChatClient(settings)
    solver = TaskSolver(settings, chat_client=chat_client, tools=tools)
    runner = ArenaRunner(settings, arena_client=arena_client, solver=solver)
    run_state = await runner.run(max_attempts=max_attempts, auto_continue=auto_continue)

    typer.echo(f"run_id={run_state.run_id}")
    typer.echo(f"agent_id={run_state.agent_id}")
    typer.echo(f"tasks_attempted={run_state.tasks_attempted}")
    typer.echo(f"total_score={run_state.total_score}")
    typer.echo(f"average_score={run_state.average_score:.2f}")
    typer.echo(f"current_level={run_state.current_level}")
    for attempt in run_state.history:
        typer.echo(
            f"L{attempt.level} {attempt.title} submitted={attempt.submitted} score={attempt.score} tools={','.join(attempt.used_tools) or 'none'}"
        )


async def _check_async(settings: Settings, live: bool) -> None:
    chat_client = LiteLLMChatClient(settings)
    models = await chat_client.list_models()
    typer.echo(f"LiteLLM reachable. Found {len(models)} models.")
    for model in models[:10]:
        typer.echo(f"- {model}")
    if live:
        typer.echo(f"Arena endpoint configured: {settings.arena_endpoint}")
        typer.echo("Live Arena calls were not executed by check, to avoid mutating your leaderboard state.")


@app.command()
def run(
    max_attempts: int | None = typer.Option(None, help="Maximum task attempts to execute."),
    once: bool = typer.Option(False, "--once", help="Run exactly one task attempt."),
    debug: bool = typer.Option(False, help="Enable debug logging."),
) -> None:
    settings = Settings(debug=debug)
    settings.ensure_runtime_credentials()
    _configure_logging(settings.debug)
    _maybe_enable_tracing(settings)
    attempts = 1 if once else (max_attempts or settings.max_attempts)
    asyncio.run(_run_async(settings, max_attempts=attempts, auto_continue=not once))


@app.command()
def check(
    live: bool = typer.Option(False, "--live", help="Also validate live credentials are present."),
    debug: bool = typer.Option(False, help="Enable debug logging."),
) -> None:
    settings = Settings(debug=debug)
    if live:
        settings.ensure_runtime_credentials()
    if not settings.litellm_api_key:
        raise typer.BadParameter("LITELLM_API_KEY is required for check.")
    _configure_logging(settings.debug)
    asyncio.run(_check_async(settings, live=live))


def main() -> None:
    app()


if __name__ == "__main__":
    main()
