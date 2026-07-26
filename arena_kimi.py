from arena_agent_core import DEFAULT_KIMI_MODEL, ModelSpec, build_agent_config, run_sync


CONFIG = build_agent_config(
    default_agent_name="Agent_grahite-kk2",
    agent_stack="Python / FastMCP / Kimi orchestrator / bounded research + verification",
    main_candidates=[ModelSpec("litellm", DEFAULT_KIMI_MODEL)],
    planner_candidates=[ModelSpec("litellm", DEFAULT_KIMI_MODEL)],
    worker_candidates=[ModelSpec("litellm", DEFAULT_KIMI_MODEL)],
    reviewer_candidates=[ModelSpec("litellm", DEFAULT_KIMI_MODEL)],
    worker_count=5,
    max_search_queries=2,
)


if __name__ == "__main__":
    run_sync(CONFIG)