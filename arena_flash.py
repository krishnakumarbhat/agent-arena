from arena_agent_core import DEFAULT_KIMI_MODEL, ModelSpec, build_agent_config, run_sync


CONFIG = build_agent_config(
    default_agent_name="Agent_grahite-kk2",
    agent_stack="Python / FastMCP / Gemini Flash high-thinking orchestrator / Kimi fallback",
    main_candidates=[
        ModelSpec("gemini", "gemini-3.1-flash-lite-preview", thinking_level="high"),
        ModelSpec("litellm", DEFAULT_KIMI_MODEL),
    ],
    planner_candidates=[
        ModelSpec("gemini", "gemini-3.1-flash-lite-preview", thinking_level="high"),
        ModelSpec("litellm", DEFAULT_KIMI_MODEL),
    ],
    worker_candidates=[
        ModelSpec("gemini", "gemini-3.1-flash-lite-preview", thinking_level="high"),
        ModelSpec("litellm", DEFAULT_KIMI_MODEL),
    ],
    reviewer_candidates=[
        ModelSpec("gemini", "gemini-3.1-flash-lite-preview", thinking_level="high"),
        ModelSpec("litellm", DEFAULT_KIMI_MODEL),
    ],
    worker_count=6,
    max_search_queries=2,
)


if __name__ == "__main__":
    run_sync(CONFIG)