from __future__ import annotations

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
        validate_default=True,
    )

    arena_endpoint: str = Field(
        default="https://agent-arena-623774504237.asia-southeast1.run.app/mcp",
        validation_alias=AliasChoices("AGENT_ARENA_MCP_ENDPOINT", "MCP_ENDPOINT"),
    )
    id_token: str = Field(
        default="",
        validation_alias=AliasChoices("AGENT_ARENA_ID_TOKEN", "ID_TOKEN"),
    )
    agent_name: str = Field(
        default="LangGraph Arena Agent",
        validation_alias=AliasChoices("AGENT_ARENA_AGENT_NAME", "AGENT_NAME"),
    )
    agent_stack: str = Field(
        default="Python / LangGraph / LiteLLM",
        validation_alias=AliasChoices("AGENT_ARENA_AGENT_STACK", "AGENT_STACK"),
    )
    team_members: str = Field(
        default="",
        validation_alias=AliasChoices("AGENT_ARENA_TEAM_MEMBERS", "TEAM_MEMBERS"),
    )
    linkedin_url: str = Field(
        default="",
        validation_alias=AliasChoices("AGENT_ARENA_LINKEDIN_URL", "LINKEDIN_URL"),
    )
    github_url: str = Field(
        default="",
        validation_alias=AliasChoices("AGENT_ARENA_GITHUB_URL", "GITHUB_URL"),
    )
    model_name: str = Field(
        default="gemini-2.0-flash",
        validation_alias=AliasChoices("AGENT_ARENA_MODEL", "MODEL"),
    )
    litellm_base_url: str = Field(
        default="https://ai-core-workshops.com",
        validation_alias=AliasChoices("LITELLM_BASE_URL", "AGENT_ARENA_LITELLM_BASE_URL"),
    )
    litellm_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("LITELLM_API_KEY", "AGENT_ARENA_LITELLM_API_KEY"),
    )
    max_attempts: int = Field(
        default=3,
        validation_alias=AliasChoices("AGENT_ARENA_MAX_ATTEMPTS", "MAX_ATTEMPTS"),
    )
    max_solver_rounds: int = Field(
        default=6,
        validation_alias=AliasChoices("AGENT_ARENA_MAX_SOLVER_ROUNDS", "MAX_SOLVER_ROUNDS"),
    )
    max_tool_output_chars: int = Field(default=4000)
    temperature: float = Field(default=0.1)
    request_timeout_seconds: float = Field(default=45.0)
    web_search_timeout_seconds: float = Field(default=15.0)
    python_timeout_seconds: float = Field(default=10.0)
    user_agent: str = Field(default="agent-arena-langgraph/0.1.0")
    traceloop_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("TRACELOOP_API_KEY", "AGENT_ARENA_TRACELOOP_API_KEY"),
    )
    debug: bool = Field(
        default=False,
        validation_alias=AliasChoices("AGENT_ARENA_DEBUG", "DEBUG"),
    )
    extra_solver_instructions: str = Field(default="")

    @property
    def litellm_api_base(self) -> str:
        base = self.litellm_base_url.rstrip("/")
        return base if base.endswith("/v1") else f"{base}/v1"

    def ensure_runtime_credentials(self) -> None:
        missing = []
        if not self.id_token:
            missing.append("AGENT_ARENA_ID_TOKEN")
        if not self.github_url:
            missing.append("AGENT_ARENA_GITHUB_URL")
        if not self.linkedin_url:
            missing.append("AGENT_ARENA_LINKEDIN_URL")
        if not self.litellm_api_key:
            missing.append("LITELLM_API_KEY")
        if missing:
            joined = ", ".join(missing)
            raise ValueError(f"Missing required environment variables: {joined}")
