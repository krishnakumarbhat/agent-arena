"""dum++.py — efficient Agent Arena entrypoint.

This file keeps the user's original script name but routes execution through the
maintained competition runtime in arena_agent_core.py. The previous Google ADK
implementation cannot run in this workspace because the installed ADK stack is
incompatible with the available google-genai types.
"""

from arena_agent_core import DEFAULT_KIMI_MODEL, ModelSpec, build_agent_config, run_sync


CONFIG = build_agent_config(
    default_agent_name="Agent_grahite-kk2",
    agent_stack="Python / FastMCP / Kimi orchestrator / Gemini Pro fallback / Flash verification / bounded parallel research",
    main_candidates=[
        ModelSpec("litellm", DEFAULT_KIMI_MODEL),
        ModelSpec("gemini", "gemini-3.1-pro-preview"),
    ],
    planner_candidates=[
        ModelSpec("litellm", DEFAULT_KIMI_MODEL),
        ModelSpec("gemini", "gemini-3.1-flash-lite-preview", thinking_level="high"),
    ],
    worker_candidates=[
        ModelSpec("gemini", "gemini-3.1-flash-lite-preview", thinking_level="high"),
        ModelSpec("litellm", DEFAULT_KIMI_MODEL),
    ],
    reviewer_candidates=[
        ModelSpec("litellm", DEFAULT_KIMI_MODEL),
        ModelSpec("gemini", "gemini-3.1-flash-lite-preview", thinking_level="high"),
    ],
    worker_count=6,
    max_search_queries=2,
    max_url_fetches=2,
    max_calculations=2,
)


if __name__ == "__main__":
    run_sync(CONFIG)
