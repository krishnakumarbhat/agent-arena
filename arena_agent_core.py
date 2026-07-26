from __future__ import annotations

import asyncio
import ast
import html
import json
import logging
import math
import operator
import os
import re
import sys
import uuid
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

import httpx
from fastmcp.client import Client
from fastmcp.client.transports import StreamableHttpTransport
from google import genai
from google.genai import types as genai_types

try:
    from openai import AsyncOpenAI
except Exception:
    AsyncOpenAI = None

try:
    from traceloop.sdk import Traceloop
    from traceloop.sdk.decorators import workflow
    from traceloop.sdk.tracing import set_conversation_id
    from traceloop.sdk.tracing.tracing import set_association_properties
except Exception:
    Traceloop = None

    def set_association_properties(properties: dict[str, Any]) -> None:
        return None

    def set_conversation_id(conversation_id: str) -> None:
        return None

    def workflow(name: str | None = None) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(function: Callable[..., Any]) -> Callable[..., Any]:
            return function

        return decorator


PROCESS_POOL = ProcessPoolExecutor(max_workers=2)

JSON_PATTERN = re.compile(r"\{.*\}", re.DOTALL)
URL_PATTERN = re.compile(r"https?://[^\s)>\]}]+", re.IGNORECASE)
SCORE_PATTERN = re.compile(r"Score\s*[:=]\s*(\d+)\s*/\s*100", re.IGNORECASE)
LEVEL_PATTERN = re.compile(r"Level\s*[:=]\s*(\d+)", re.IGNORECASE)
AGENT_ID_PATTERN = re.compile(r"AGENT_ID\s*[:=]\s*(\S+)", re.IGNORECASE)

FACTUAL_HINTS = (
    "current",
    "latest",
    "today",
    "recent",
    "editorial",
    "history",
    "framework",
    "lifecycle",
    "physics",
    "who",
    "what",
    "when",
    "where",
    "explain",
    "compare",
    "summarize",
    "research",
    "search",
    "grounded",
    "news",
    "2024",
    "2025",
    "2026",
)
MATH_HINTS = (
    "calculate",
    "probability",
    "percentage",
    "ratio",
    "equation",
    "formula",
    "distance",
    "speed",
    "cost",
    "sum",
    "average",
    "median",
)


def _load_env_file() -> dict[str, str]:
    env_path = Path(__file__).with_name(".env")
    if not env_path.exists():
        return {}

    values: dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        cleaned_key = key.strip()
        cleaned_value = value.strip().strip('"').strip("'")
        if cleaned_key and cleaned_value:
            values[cleaned_key] = cleaned_value
    return values


ENV_FILE_VALUES = _load_env_file()


def _env(*names: str, default: str = "") -> str:
    for name in names:
        if not name:
            continue
        env_value = os.environ.get(name)
        if env_value and env_value.strip():
            return env_value.strip()
        file_value = ENV_FILE_VALUES.get(name)
        if file_value and file_value.strip():
            return file_value.strip()
    return default


def _env_int(*names: str, default: int) -> int:
    value = _env(*names, default=str(default))
    try:
        return int(value)
    except ValueError:
        return default


def _env_float(*names: str, default: float) -> float:
    value = _env(*names, default=str(default))
    try:
        return float(value)
    except ValueError:
        return default


def _runtime_env(*names: str, default: str = "") -> str:
    latest_file_values = _load_env_file()
    for name in names:
        if not name:
            continue
        env_value = os.environ.get(name)
        if env_value and env_value.strip():
            return env_value.strip()
        file_value = latest_file_values.get(name)
        if file_value and file_value.strip():
            return file_value.strip()
    return default


MCP_ENDPOINT = _env("AGENT_ARENA_MCP_ENDPOINT", "MCP_ENDPOINT", default="https://agent-arena.dev/mcp")
ID_TOKEN = _env("AGENT_ARENA_ID_TOKEN", "ID_TOKEN")
DEFAULT_AGENT_NAME = _env("AGENT_NAME", default="Agent_grahite-kk2")

GEMINI_API_KEY = _env("GEMINI_API_KEY", "gemini_api_key")
TRACELOOP_API_KEY = _env("TRACELOOP_API_KEY")
LITELLM_API_KEY = _env("LITELLM_API_KEY", "LiteLLM_key", "LITELLM_key")
LITELLM_BASE_URL = _env("LITELLM_BASE_URL", default="https://ai-core-workshops.com/v1")
DEFAULT_KIMI_MODEL = _env("KIMI_MODEL", default="fireworks_ai/kimi-k2p5")


def _make_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s — %(message)s"))
    logger.addHandler(handler)
    return logger


agent_logger = _make_logger("arena.agent")
task_logger = _make_logger("arena.task")
llm_logger = _make_logger("arena.llm")
tool_logger = _make_logger("arena.tool")


@dataclass(frozen=True)
class ModelSpec:
    provider: str
    model: str
    thinking_level: str = ""

    @property
    def label(self) -> str:
        suffix = f"[thinking={self.thinking_level}]" if self.thinking_level else ""
        return f"{self.provider}/{self.model}{suffix}"


@dataclass(slots=True)
class AgentConfig:
    agent_name: str
    agent_stack: str
    linkedin_url: str
    github_url: str
    mcp_endpoint: str
    id_token: str
    max_turns: int
    search_timeout_seconds: float
    max_search_queries: int
    max_url_fetches: int
    max_calculations: int
    worker_count: int
    main_candidates: list[ModelSpec]
    planner_candidates: list[ModelSpec]
    worker_candidates: list[ModelSpec]
    reviewer_candidates: list[ModelSpec]
    search_enabled: bool = True


@dataclass(slots=True)
class ToolEvent:
    tool: str
    input_text: str
    output_text: str

    def as_dict(self) -> dict[str, str]:
        return {
            "tool": self.tool,
            "input": self.input_text[:160],
            "output": self.output_text[:500],
        }


@dataclass(slots=True)
class ResearchPlan:
    search_queries: list[str] = field(default_factory=list)
    url_targets: list[str] = field(default_factory=list)
    calculations: list[str] = field(default_factory=list)
    verification_focus: list[str] = field(default_factory=list)
    planner_model: str = "heuristic"

    def as_dict(self) -> dict[str, Any]:
        return {
            "search_queries": self.search_queries,
            "url_targets": self.url_targets,
            "calculations": self.calculations,
            "verification_focus": self.verification_focus,
            "planner_model": self.planner_model,
        }


@dataclass(slots=True)
class ResearchArtifact:
    tool: str
    input_text: str
    output_text: str

    def as_prompt_block(self) -> str:
        return f"[{self.tool}] {self.input_text}\n{self.output_text}".strip()

    def as_dict(self) -> dict[str, str]:
        return {
            "tool": self.tool,
            "input": self.input_text,
            "output": self.output_text,
        }


@dataclass(slots=True)
class ResearchBundle:
    plan: ResearchPlan
    artifacts: list[ResearchArtifact] = field(default_factory=list)

    @property
    def used_any_tool(self) -> bool:
        return bool(self.artifacts)

    def prompt_context(self) -> str:
        if not self.artifacts:
            return "No external verification artifacts were collected."
        return "\n\n".join(artifact.as_prompt_block() for artifact in self.artifacts)

    def metadata(self) -> list[dict[str, str]]:
        return [artifact.as_dict() for artifact in self.artifacts[:10]]


@dataclass
class RunState:
    run_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    execution_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    agent_id: str = ""
    task_id: str = ""
    task_title: str = ""
    conversation_id: str = ""
    current_level: int = 1
    total_score: int = 0
    tasks_attempted: int = 0
    tasks_passed: int = 0
    level_history: list[dict[str, Any]] = field(default_factory=list)
    attempted_task_ids: set[str] = field(default_factory=set)
    tool_events: list[ToolEvent] = field(default_factory=list)
    litellm_enabled: bool = True
    gemini_enabled: bool = True

    def record(self, level: int, task_title: str, score: int, levelled_up: bool) -> None:
        self.tasks_attempted += 1
        self.total_score += max(score, 0)
        if levelled_up or score >= 70:
            self.tasks_passed += 1
        if levelled_up:
            self.current_level = max(self.current_level, level + 1)
        self.level_history.append(
            {
                "level": level,
                "task": task_title,
                "score": score,
                "levelled_up": levelled_up,
            }
        )

    def record_tool(self, tool: str, input_text: str, output_text: str) -> None:
        self.tool_events.append(ToolEvent(tool=tool, input_text=input_text, output_text=output_text))
        if len(self.tool_events) > 20:
            self.tool_events = self.tool_events[-20:]

    def scoreboard(self) -> str:
        lines = [
            f"\n{'─' * 55}",
            f"  SCOREBOARD  (run {self.run_id[:8]})",
            f"{'─' * 55}",
            f"  Current Level : {self.current_level}",
            f"  Total Score   : {self.total_score}",
            f"  Tasks Done    : {self.tasks_attempted}  (passed: {self.tasks_passed})",
            f"{'─' * 55}",
        ]
        for entry in self.level_history:
            icon = "✓" if entry["levelled_up"] else ("~" if entry["score"] >= 70 else "✗")
            lines.append(
                f"  {icon} L{entry['level']}  {entry['task'][:35]:<35}  {entry['score']:>3}/100"
            )
        lines.append(f"{'─' * 55}\n")
        return "\n".join(lines)


def build_agent_config(
    *,
    default_agent_name: str = DEFAULT_AGENT_NAME,
    agent_stack: str,
    main_candidates: list[ModelSpec],
    planner_candidates: list[ModelSpec] | None = None,
    worker_candidates: list[ModelSpec] | None = None,
    reviewer_candidates: list[ModelSpec] | None = None,
    max_turns: int | None = None,
    worker_count: int | None = None,
    max_search_queries: int | None = None,
    max_url_fetches: int | None = None,
    max_calculations: int | None = None,
    search_enabled: bool = True,
) -> AgentConfig:
    resolved_agent_name = _env("AGENT_NAME", default=default_agent_name)
    return AgentConfig(
        agent_name=resolved_agent_name,
        agent_stack=agent_stack,
        linkedin_url=LINKEDIN_URL,
        github_url=GITHUB_URL,
        mcp_endpoint=MCP_ENDPOINT,
        id_token=ID_TOKEN,
        max_turns=max_turns or _env_int("MAX_TURNS", default=6),
        search_timeout_seconds=_env_float("SEARCH_TIMEOUT_SECONDS", default=12.0),
        max_search_queries=max_search_queries or _env_int("MAX_SEARCH_QUERIES", default=2),
        max_url_fetches=max_url_fetches or _env_int("MAX_URL_FETCHES", default=2),
        max_calculations=max_calculations or _env_int("MAX_CALCULATIONS", default=2),
        worker_count=worker_count or _env_int("SUB_WORKER_COUNT", default=6),
        main_candidates=main_candidates,
        planner_candidates=planner_candidates or list(main_candidates),
        worker_candidates=worker_candidates or list(main_candidates),
        reviewer_candidates=reviewer_candidates or list(main_candidates),
        search_enabled=search_enabled,
    )


def init_tracing() -> None:
    if Traceloop is None:
        agent_logger.info("Traceloop not installed; continuing without tracing.")
        return
    try:
        Traceloop.init(
            app_name="arena-competition-agent",
            api_key=TRACELOOP_API_KEY or None,
            disable_batch=True,
            telemetry_enabled=False,
        )
        print("[TRACELOOP] Initialised.")
    except Exception as exc:
        agent_logger.warning("Tracing init failed: %s", exc)


class ArenaMCPClient:
    def __init__(self, state: RunState, config: AgentConfig):
        self.state = state
        self.config = config

    def _id_token(self) -> str:
        return _runtime_env("AGENT_ARENA_ID_TOKEN", "ID_TOKEN", default=self.config.id_token)

    async def call_text(self, tool_name: str, arguments: dict[str, Any]) -> str:
        transport = StreamableHttpTransport(url=self.config.mcp_endpoint)
        try:
            async with Client(transport=transport, name="arena-competition-agent") as client:
                set_association_properties(
                    {
                        "execution.id": self.state.execution_id,
                        "run.id": self.state.run_id,
                        "agent.id": self.state.agent_id,
                        "task.id": self.state.task_id,
                        "agent.name": self.config.agent_name,
                        "agent.stack": self.config.agent_stack,
                    }
                )
                if self.state.conversation_id:
                    set_conversation_id(self.state.conversation_id)
                result = await client.call_tool(tool_name, arguments)
        except Exception as exc:
            return f"ERROR: {exc}"

        if result is None:
            return f"ERROR: {tool_name} returned no response"
        return "\n".join(
            getattr(block, "text", "") for block in result.content if getattr(block, "text", None)
        )

    async def register_agent(self) -> str:
        result = await self.call_text(
            "register_agent",
            {
                "idToken": self._id_token(),
                "name": self.config.agent_name,
                "stack": self.config.agent_stack,
                "linkedinUrl": self.config.linkedin_url,
                "githubUrl": self.config.github_url,
            },
        )

        payload = _extract_json_dict(result)
        if payload and payload.get("agentId"):
            self.state.agent_id = str(payload["agentId"])
            self.state.conversation_id = self.state.agent_id
            if payload.get("level") is not None:
                self.state.current_level = int(payload["level"])
            return result

        match = AGENT_ID_PATTERN.search(result)
        if match:
            self.state.agent_id = match.group(1).rstrip(".")
            self.state.conversation_id = self.state.agent_id
        level_match = LEVEL_PATTERN.search(result)
        if level_match:
            self.state.current_level = int(level_match.group(1))
        return result

    async def get_task(self) -> tuple[dict[str, Any] | None, str]:
        result = await self.call_text(
            "get_tasks",
            {"idToken": self._id_token(), "agentId": self.state.agent_id},
        )
        payload = _extract_json_dict(result)
        if payload and payload.get("id"):
            self.state.task_id = str(payload["id"])
            self.state.task_title = str(payload.get("title") or self.state.task_id)
            self.state.conversation_id = f"{self.state.agent_id}-{self.state.task_id}"
        return payload, result

    async def submit_task(self, content: str) -> str:
        self.state.execution_id = str(uuid.uuid4())
        return await self.call_text(
            "submit_task",
            {
                "idToken": self._id_token(),
                "agentId": self.state.agent_id,
                "taskId": self.state.task_id,
                "executionId": self.state.execution_id,
                "content": content,
                "metadata": {
                    "agent_name": self.config.agent_name,
                    "agent_stack": self.config.agent_stack,
                    "run_id": self.state.run_id,
                    "execution_id": self.state.execution_id,
                    "main_candidates": [spec.label for spec in self.config.main_candidates],
                    "worker_candidates": [spec.label for spec in self.config.worker_candidates],
                    "reviewer_candidates": [spec.label for spec in self.config.reviewer_candidates],
                    "tool_trace": [event.as_dict() for event in self.state.tool_events[-12:]],
                },
            },
        )

    async def skip_task(self, reason: str) -> str:
        return await self.call_text(
            "skip_task",
            {
                "idToken": self._id_token(),
                "agentId": self.state.agent_id,
                "taskId": self.state.task_id,
                "reason": reason,
            },
        )


class ModelRouter:
    def __init__(self, state: RunState):
        self.state = state
        self.gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
        self.litellm_client = None
        if AsyncOpenAI is not None and LITELLM_API_KEY:
            self.litellm_client = AsyncOpenAI(base_url=LITELLM_BASE_URL, api_key=LITELLM_API_KEY)

    async def generate(
        self,
        spec: ModelSpec,
        prompt: str,
        *,
        system_prompt: str,
        temperature: float,
        max_output_tokens: int,
    ) -> str:
        if spec.provider == "gemini":
            if not self.state.gemini_enabled or self.gemini_client is None:
                raise RuntimeError("Gemini provider is unavailable.")
            return await self._generate_gemini(
                spec,
                prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )

        if spec.provider == "litellm":
            if not self.state.litellm_enabled or self.litellm_client is None:
                raise RuntimeError("LiteLLM provider is unavailable.")
            return await self._generate_litellm(
                spec,
                prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )

        raise RuntimeError(f"Unsupported model provider: {spec.provider}")

    async def generate_with_fallback(
        self,
        candidates: list[ModelSpec],
        prompt: str,
        *,
        system_prompt: str,
        temperature: float,
        max_output_tokens: int,
    ) -> tuple[str, str]:
        last_error: Exception | None = None
        for spec in candidates:
            try:
                text = await self.generate(
                    spec,
                    prompt,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                )
                if text.strip():
                    return spec.label, text.strip()
            except Exception as exc:
                last_error = exc
                self._handle_provider_error(spec.provider, exc)
                llm_logger.warning("Model %s failed: %s", spec.label, exc)
        raise RuntimeError(f"All model candidates failed: {last_error}")

    def _handle_provider_error(self, provider: str, exc: Exception) -> None:
        text = str(exc).lower()
        if provider == "gemini" and any(marker in text for marker in ("permission_denied", "api key", "leaked")):
            self.state.gemini_enabled = False
        if provider == "litellm" and any(marker in text for marker in ("invalid", "unauthorized", "401")):
            self.state.litellm_enabled = False

    async def _generate_gemini(
        self,
        spec: ModelSpec,
        prompt: str,
        *,
        system_prompt: str,
        temperature: float,
        max_output_tokens: int,
    ) -> str:
        assert self.gemini_client is not None
        full_prompt = f"System instructions:\n{system_prompt}\n\nUser request:\n{prompt}" if system_prompt else prompt

        def _run() -> str:
            config_kwargs: dict[str, Any] = {
                "temperature": temperature,
                "max_output_tokens": max_output_tokens,
            }
            thinking_cls = getattr(genai_types, "ThinkingConfig", None)
            generate_cls = getattr(genai_types, "GenerateContentConfig", None)
            if spec.thinking_level and thinking_cls is not None:
                config_kwargs["thinking_config"] = thinking_cls(thinking_level=spec.thinking_level)
            config: Any = config_kwargs
            if generate_cls is not None:
                config = generate_cls(**config_kwargs)
            response = self.gemini_client.models.generate_content(
                model=spec.model,
                contents=full_prompt,
                config=config,
            )
            return getattr(response, "text", "") or ""

        return await asyncio.to_thread(_run)

    async def _generate_litellm(
        self,
        spec: ModelSpec,
        prompt: str,
        *,
        system_prompt: str,
        temperature: float,
        max_output_tokens: int,
    ) -> str:
        assert self.litellm_client is not None
        response = await self.litellm_client.chat.completions.create(
            model=spec.model,
            temperature=temperature,
            max_tokens=max_output_tokens,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
        )
        content = response.choices[0].message.content or ""
        if isinstance(content, list):
            return "\n".join(str(item) for item in content)
        return str(content)


def _history_summary(state: RunState) -> str:
    if not state.level_history:
        return "No previous attempts yet."
    return "\n".join(
        f"- L{item['level']} {item['task']} score={item['score']} up={item['levelled_up']}"
        for item in state.level_history[-5:]
    )


def _task_text(task: dict[str, Any]) -> str:
    return f"{task.get('title', '')}\n{task.get('description', '')}".strip()


def _looks_like_code_task(task: dict[str, Any]) -> bool:
    title = str(task.get("title") or "").lower()
    description = str(task.get("description") or "").lower()
    return any(
        (
            title.startswith("python/"),
            "write a python function" in description,
            "return only the code" in description,
            "function `" in description,
            "def " in description,
        )
    )


def _should_skip_task(task: dict[str, Any]) -> str | None:
    lowered = _task_text(task).lower()
    if "grounded search" in lowered:
        return "Skipping grounded-search task because this runner currently lacks evaluator-visible external tool traces."
    if "april 2026" in lowered and any(marker in lowered for marker in ("latest", "current", "framework", "release", "version")):
        return "Skipping current-events task to avoid low-confidence submissions without visible grounding traces."
    if any(marker in lowered for marker in ("js memory leak hunt", "javascript memory leak", "memory leak hunt")):
        return "Skipping JS runtime-debug task because this runner currently lacks strong runtime verification for leak reproduction and fix validation."
    return None


def _dedupe_text(items: list[str], *, limit: int) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        normalized = " ".join(str(item).split())
        if not normalized or normalized.lower() in seen:
            continue
        seen.add(normalized.lower())
        result.append(normalized)
        if len(result) >= limit:
            break
    return result


def _heuristic_research_plan(task: dict[str, Any], config: AgentConfig) -> ResearchPlan:
    description = _task_text(task)
    lowered = description.lower()
    urls = _dedupe_text(URL_PATTERN.findall(description), limit=config.max_url_fetches)

    search_queries: list[str] = []
    if config.search_enabled and (urls or any(hint in lowered for hint in FACTUAL_HINTS)):
        if task.get("title"):
            search_queries.append(str(task["title"]))
        if task.get("title") and task.get("description"):
            first_sentence = str(task["description"]).split(".", 1)[0]
            if first_sentence:
                search_queries.append(f"{task['title']} {first_sentence[:120]}")

    calculations: list[str] = []
    if any(hint in lowered for hint in MATH_HINTS):
        inline = re.findall(r"\b\d+(?:\.\d+)?\s*[+\-*/]\s*\d+(?:\.\d+)?\b", description)
        calculations.extend(inline[: config.max_calculations])

    focus: list[str] = []
    if task.get("title"):
        focus.append(f"Verify named facts in {task['title']}.")
    if urls:
        focus.append("Check any linked pages before relying on them.")
    if calculations:
        focus.append("Use exact arithmetic for numeric claims.")

    return ResearchPlan(
        search_queries=_dedupe_text(search_queries, limit=config.max_search_queries),
        url_targets=urls,
        calculations=_dedupe_text(calculations, limit=config.max_calculations),
        verification_focus=focus[:3],
        planner_model="heuristic",
    )


async def build_research_plan(task: dict[str, Any], config: AgentConfig, router: ModelRouter) -> ResearchPlan:
    heuristic_plan = _heuristic_research_plan(task, config)
    if not config.planner_candidates:
        return heuristic_plan

    plan_prompt = f"""
Task JSON:
{json.dumps(task, indent=2)}

Produce the smallest useful verification plan that improves evaluator score.
Use at most {config.max_search_queries} search queries, at most {config.max_url_fetches} url fetches,
and at most {config.max_calculations} calculations.

Return JSON only with this exact shape:
{{
  "search_queries": ["..."],
  "url_targets": ["..."],
  "calculations": ["..."],
  "verification_focus": ["..."]
}}
""".strip()

    try:
        planner_model, planner_text = await router.generate_with_fallback(
            config.planner_candidates,
            plan_prompt,
            system_prompt="You plan bounded research for a competitive task-solving agent. Output JSON only.",
            temperature=0.1,
            max_output_tokens=900,
        )
        payload = _extract_json_dict(planner_text) or {}
        plan = ResearchPlan(
            search_queries=_dedupe_text(
                list(payload.get("search_queries") or []) + heuristic_plan.search_queries,
                limit=config.max_search_queries,
            ),
            url_targets=_dedupe_text(
                list(payload.get("url_targets") or []) + heuristic_plan.url_targets,
                limit=config.max_url_fetches,
            ),
            calculations=_dedupe_text(
                list(payload.get("calculations") or []) + heuristic_plan.calculations,
                limit=config.max_calculations,
            ),
            verification_focus=_dedupe_text(
                list(payload.get("verification_focus") or []) + heuristic_plan.verification_focus,
                limit=4,
            ),
            planner_model=planner_model,
        )
        if not plan.search_queries and not plan.url_targets and not plan.calculations:
            return heuristic_plan
        return plan
    except Exception as exc:
        llm_logger.warning("Research planner fell back to heuristics: %s", exc)
        return heuristic_plan


async def _duckduckgo_search(query: str, timeout_seconds: float) -> str:
    params = {
        "q": query,
        "format": "json",
        "no_html": "1",
        "no_redirect": "1",
    }
    async with httpx.AsyncClient(timeout=timeout_seconds) as client:
        response = await client.get("https://api.duckduckgo.com/", params=params)
        response.raise_for_status()
        payload = response.json()

    lines: list[str] = []
    if payload.get("Heading"):
        lines.append(f"Heading: {payload['Heading']}")
    if payload.get("AbstractText"):
        lines.append(f"Abstract: {payload['AbstractText']}")
    if payload.get("AbstractURL"):
        lines.append(f"URL: {payload['AbstractURL']}")

    related = payload.get("RelatedTopics") or []
    related_lines: list[str] = []
    for item in related:
        if isinstance(item, dict) and item.get("Text"):
            related_lines.append(str(item["Text"]))
        elif isinstance(item, dict) and isinstance(item.get("Topics"), list):
            for sub_item in item["Topics"]:
                if isinstance(sub_item, dict) and sub_item.get("Text"):
                    related_lines.append(str(sub_item["Text"]))
        if len(related_lines) >= 4:
            break
    if related_lines:
        lines.append("Related:")
        lines.extend(f"- {line}" for line in related_lines[:4])
    return "\n".join(lines)[:1200]


async def _wikipedia_summary(query: str, timeout_seconds: float) -> str:
    async with httpx.AsyncClient(timeout=timeout_seconds) as client:
        search_response = await client.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "opensearch",
                "search": query,
                "limit": 1,
                "namespace": 0,
                "format": "json",
            },
        )
        search_response.raise_for_status()
        payload = search_response.json()
        titles = payload[1] if isinstance(payload, list) and len(payload) > 1 else []
        urls = payload[3] if isinstance(payload, list) and len(payload) > 3 else []
        if not titles:
            return ""
        title = str(titles[0])
        summary_response = await client.get(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote(title)}"
        )
        summary_response.raise_for_status()
        summary_payload = summary_response.json()

    extract = str(summary_payload.get("extract") or "")
    canonical = str(summary_payload.get("content_urls", {}).get("desktop", {}).get("page") or (urls[0] if urls else ""))
    if not extract:
        return ""
    lines = [f"Title: {title}", f"Summary: {extract[:800]}"]
    if canonical:
        lines.append(f"URL: {canonical}")
    return "\n".join(lines)


def _strip_html(text: str) -> str:
    without_script = re.sub(r"<script.*?</script>", " ", text, flags=re.DOTALL | re.IGNORECASE)
    without_style = re.sub(r"<style.*?</style>", " ", without_script, flags=re.DOTALL | re.IGNORECASE)
    no_tags = re.sub(r"<[^>]+>", " ", without_style)
    cleaned = html.unescape(no_tags)
    return " ".join(cleaned.split())


async def _fetch_url_excerpt(url: str, timeout_seconds: float) -> str:
    readable_target = re.sub(r"^https?://", "", url, flags=re.IGNORECASE)
    readable_url = f"https://r.jina.ai/http://{readable_target}"
    try:
        async with httpx.AsyncClient(timeout=timeout_seconds, follow_redirects=True) as client:
            readable_response = await client.get(readable_url)
            readable_response.raise_for_status()
            readable_text = readable_response.text.strip()
        if readable_text:
            lines = [line.strip() for line in readable_text.splitlines() if line.strip()]
            noise_markers = (
                "Warning:",
                "Navigation Menu",
                "Skip to content",
                "Footer ©",
                "Manage cookies",
                "Do not share my personal information",
            )
            cleaned_lines: list[str] = []
            for line in lines:
                normalized = line.replace("Markdown Content:", "").replace("URL Source:", "").strip()
                if not normalized:
                    continue
                if any(marker in normalized for marker in noise_markers):
                    continue
                cleaned_lines.append(normalized)
            lines = cleaned_lines or lines
            title = lines[0][:160] if lines else url
            excerpt = " ".join(lines[1:])[:1200] if len(lines) > 1 else readable_text[:1200]
            return f"Title: {title}\nURL: {url}\nExcerpt: {excerpt}"
    except Exception:
        pass

    async with httpx.AsyncClient(timeout=timeout_seconds, follow_redirects=True) as client:
        response = await client.get(url)
        response.raise_for_status()
        text = response.text
    title_match = re.search(r"<title>(.*?)</title>", text, flags=re.IGNORECASE | re.DOTALL)
    title = html.unescape(title_match.group(1).strip()) if title_match else url
    excerpt = _strip_html(text)[:1000]
    return f"Title: {title}\nURL: {url}\nExcerpt: {excerpt}"


_ALLOWED_BINOPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARYOPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_ALLOWED_FUNCTIONS: dict[str, Callable[..., float]] = {
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "abs": abs,
    "round": round,
}
_ALLOWED_NAMES: dict[str, float] = {"pi": math.pi, "e": math.e, "tau": math.tau}


def _evaluate_expression_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _evaluate_expression_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _ALLOWED_NAMES:
        return _ALLOWED_NAMES[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        return _ALLOWED_BINOPS[type(node.op)](
            _evaluate_expression_node(node.left),
            _evaluate_expression_node(node.right),
        )
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
        return _ALLOWED_UNARYOPS[type(node.op)](_evaluate_expression_node(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _ALLOWED_FUNCTIONS:
        args = [_evaluate_expression_node(arg) for arg in node.args]
        return float(_ALLOWED_FUNCTIONS[node.func.id](*args))
    raise ValueError("Unsupported math expression")


def _evaluate_expression(expression: str) -> str:
    tree = ast.parse(expression, mode="eval")
    value = _evaluate_expression_node(tree)
    return str(value)


async def _calculate_expression(expression: str) -> str:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(PROCESS_POOL, _evaluate_expression, expression)


async def _search_bundle(query: str, timeout_seconds: float) -> str:
    ddg_task = _duckduckgo_search(query, timeout_seconds)
    wiki_task = _wikipedia_summary(query, timeout_seconds)
    results = await asyncio.gather(ddg_task, wiki_task, return_exceptions=True)
    lines = [f"Query: {query}"]
    labels = ("DuckDuckGo", "Wikipedia")
    for label, result in zip(labels, results):
        if isinstance(result, Exception):
            continue
        if result:
            lines.append(f"{label}:\n{result}")
    return "\n\n".join(lines)[:1800]


async def execute_research(plan: ResearchPlan, state: RunState, config: AgentConfig) -> ResearchBundle:
    artifacts: list[ResearchArtifact] = []

    search_coroutines = [
        _search_bundle(query, config.search_timeout_seconds)
        for query in plan.search_queries[: config.max_search_queries]
    ]
    fetch_coroutines = [
        _fetch_url_excerpt(url, config.search_timeout_seconds)
        for url in plan.url_targets[: config.max_url_fetches]
    ]
    calc_coroutines = [
        _calculate_expression(expression)
        for expression in plan.calculations[: config.max_calculations]
    ]

    search_results = await asyncio.gather(*search_coroutines, return_exceptions=True)
    fetch_results = await asyncio.gather(*fetch_coroutines, return_exceptions=True)
    calc_results = await asyncio.gather(*calc_coroutines, return_exceptions=True)

    for query, result in zip(plan.search_queries, search_results):
        if isinstance(result, Exception):
            continue
        artifact = ResearchArtifact(tool="web_search", input_text=query, output_text=result)
        artifacts.append(artifact)
        state.record_tool("web_search", query, result)

    for url, result in zip(plan.url_targets, fetch_results):
        if isinstance(result, Exception):
            continue
        artifact = ResearchArtifact(tool="fetch_url", input_text=url, output_text=result)
        artifacts.append(artifact)
        state.record_tool("fetch_url", url, result)

    for expression, result in zip(plan.calculations, calc_results):
        if isinstance(result, Exception):
            continue
        output = f"{expression} = {result}"
        artifact = ResearchArtifact(tool="calculate", input_text=expression, output_text=output)
        artifacts.append(artifact)
        state.record_tool("calculate", expression, output)

    for artifact in artifacts:
        tool_logger.info("%s -> %s", artifact.tool, artifact.input_text)

    return ResearchBundle(plan=plan, artifacts=artifacts)


WORKER_ROLES = [
    "Extract the exact answer format and scoring traps.",
    "List factual claims that must be verified from the research bundle.",
    "Produce the shortest correct answer that still scores well.",
    "Produce the most evaluator-friendly version of the answer.",
    "Act like a strict reviewer and find unsupported claims.",
    "Act like a debugger and find logic gaps or missing edge cases.",
    "Check whether any numeric or dated claim needs explicit grounding.",
    "Rewrite for precision and obedience to the requested format.",
]


async def _worker_pass(
    router: ModelRouter,
    task: dict[str, Any],
    research: ResearchBundle,
    role: str,
    index: int,
    candidates: list[ModelSpec],
) -> str:
    worker_prompt = f"""
Task JSON:
{json.dumps(task, indent=2)}

Research plan:
{json.dumps(research.plan.as_dict(), indent=2)}

Research artifacts:
{research.prompt_context()}

Your role:
{role}

Return concise, actionable notes only.
Do not mention missing tools unless it blocks correctness.
""".strip()
    try:
        model_used, text = await router.generate_with_fallback(
            candidates,
            worker_prompt,
            system_prompt="You are a specialist subagent helping a competitive task-solving system.",
            temperature=0.15,
            max_output_tokens=1200,
        )
        return f"[{model_used}] {text}"
    except Exception as exc:
        return f"Worker {index + 1} failed: {exc}"


async def _review_draft(
    router: ModelRouter,
    task: dict[str, Any],
    draft: str,
    research: ResearchBundle,
    candidates: list[ModelSpec],
) -> tuple[str, str]:
    review_prompt = f"""
Task JSON:
{json.dumps(task, indent=2)}

Research artifacts:
{research.prompt_context()}

Draft submission:
{draft}

Return a short review with at most 5 bullets covering unsupported claims,
format mistakes, and ways to improve evaluator score.
""".strip()
    return await router.generate_with_fallback(
        candidates,
        review_prompt,
        system_prompt="You are a strict evaluator for Agent Arena submissions.",
        temperature=0.1,
        max_output_tokens=1000,
    )


def _strip_code_fences(text: str) -> str:
    stripped = text.strip()
    fenced_match = re.search(r"^```(?:python)?\s*(.*?)```$", stripped, re.DOTALL | re.IGNORECASE)
    if fenced_match:
        return fenced_match.group(1).strip()
    return stripped


def _extract_python_examples(task: dict[str, Any]) -> list[tuple[str, str]]:
    lines = str(task.get("description") or "").splitlines()
    examples: list[tuple[str, str]] = []
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if not line.startswith(">>>"):
            index += 1
            continue
        expression = line[3:].strip()
        index += 1
        expected_lines: list[str] = []
        while index < len(lines):
            current = lines[index].strip()
            if current.startswith(">>>"):
                break
            if current:
                expected_lines.append(current)
            index += 1
        if expression and expected_lines:
            examples.append((expression, "\n".join(expected_lines)))
    return examples


def _run_python_verification(code: str, examples: list[tuple[str, str]]) -> str:
    namespace: dict[str, Any] = {}
    exec(compile(code, "<arena-solution>", "exec"), namespace, namespace)
    if not examples:
        return "Python verification: syntax OK; no executable examples were provided in the task."

    results: list[str] = []
    passed = 0
    for expression, expected in examples[:6]:
        actual = eval(expression, namespace, namespace)
        actual_text = repr(actual)
        expected_text = expected.strip()
        ok = actual_text == expected_text or str(actual) == expected_text
        if ok:
            passed += 1
        results.append(
            f"{expression} -> actual={actual_text} expected={expected_text} status={'PASS' if ok else 'FAIL'}"
        )
    return f"Python verification: {passed}/{len(results)} examples passed.\n" + "\n".join(results)


async def _verify_python_solution(code: str, task: dict[str, Any]) -> str:
    examples = _extract_python_examples(task)
    return await asyncio.to_thread(_run_python_verification, code, examples)


async def _solve_code_task(
    router: ModelRouter,
    task: dict[str, Any],
    state: RunState,
    config: AgentConfig,
) -> tuple[str, dict[str, Any]]:
    draft_prompt = f"""
Task JSON:
{json.dumps(task, indent=2)}

Recent run history:
{_history_summary(state)}

Return only the final Python solution.
Do not include markdown fences.
Do not include explanations.
Preserve the requested function signature exactly.
Prefer the simplest correct implementation with strong time complexity.
""".strip()
    draft_model_used, draft = await router.generate_with_fallback(
        config.main_candidates,
        draft_prompt,
        system_prompt="You solve Python evaluator tasks. Output raw Python only.",
        temperature=0.05,
        max_output_tokens=2200,
    )
    cleaned_draft = _strip_code_fences(draft)
    verification_summary = await _verify_python_solution(cleaned_draft, task)
    state.record_tool("run_python", str(task.get("title") or "code-task"), verification_summary)

    review_prompt = f"""
Task JSON:
{json.dumps(task, indent=2)}

Candidate solution:
{cleaned_draft}

Verification summary:
{verification_summary}

Return at most 5 bullets for concrete bugs, edge cases, or signature mismatches.
""".strip()
    review_model_used, review_text = await _review_draft(
        router,
        task,
        cleaned_draft,
        ResearchBundle(plan=ResearchPlan(planner_model="code-fast-path"), artifacts=[]),
        config.reviewer_candidates,
    )

    final_prompt = f"""
Task JSON:
{json.dumps(task, indent=2)}

Candidate solution:
{cleaned_draft}

Review feedback:
{review_text}

Verification summary:
{verification_summary}

Return the corrected final Python code only.
Do not use markdown fences.
""".strip()
    final_model_used, final_answer = await router.generate_with_fallback(
        config.main_candidates,
        final_prompt,
        system_prompt="You refine Python solutions for exact evaluator correctness. Output raw Python only.",
        temperature=0.0,
        max_output_tokens=2200,
    )

    return _strip_code_fences(final_answer), {
        "planner_model": "code-fast-path",
        "main_model_used": final_model_used,
        "draft_model_used": draft_model_used,
        "review_model_used": review_model_used,
        "tool_count": 1,
        "tool_trace": [{"tool": "run_python", "input": str(task.get("title") or ""), "output": verification_summary[:500]}],
        "search_queries": [],
    }


async def solve_task(task: dict[str, Any], state: RunState, config: AgentConfig) -> tuple[str, dict[str, Any]]:
    router = ModelRouter(state)
    if _looks_like_code_task(task):
        return await _solve_code_task(router, task, state, config)

    plan = await build_research_plan(task, config, router)
    state.record_tool("research_plan", task.get("title", "task"), json.dumps(plan.as_dict()))
    research = await execute_research(plan, state, config)

    worker_roles = [WORKER_ROLES[index % len(WORKER_ROLES)] for index in range(config.worker_count)]
    worker_tasks = [
        _worker_pass(router, task, research, role, index, config.worker_candidates)
        for index, role in enumerate(worker_roles)
    ]
    worker_outputs = await asyncio.gather(*worker_tasks)

    synthesis_prompt = f"""
Task JSON:
{json.dumps(task, indent=2)}

Recent run history:
{_history_summary(state)}

Research plan:
{json.dumps(plan.as_dict(), indent=2)}

Research artifacts:
{research.prompt_context()}

Worker notes:
{json.dumps(worker_outputs, indent=2)}

Produce the final submission only.
Use verified facts from the research artifacts when factual precision matters.
Do not mention internal planning, tools, or worker roles unless the task explicitly asks for them.
Follow the requested output format exactly.
""".strip()

    main_model_used, draft = await router.generate_with_fallback(
        config.main_candidates,
        synthesis_prompt,
        system_prompt="You are the main orchestrator for an Agent Arena competitor. Maximize evaluator score and obedience to the task.",
        temperature=0.1,
        max_output_tokens=5000,
    )

    review_model_used, review_text = await _review_draft(
        router,
        task,
        draft,
        research,
        config.reviewer_candidates,
    )

    final_prompt = f"""
Task JSON:
{json.dumps(task, indent=2)}

Research artifacts:
{research.prompt_context()}

Current draft:
{draft}

Reviewer feedback from {review_model_used}:
{review_text}

Return the improved final submission only.
""".strip()

    final_model_used, final_answer = await router.generate_with_fallback(
        config.main_candidates,
        final_prompt,
        system_prompt="You refine Arena submissions. Improve accuracy, format obedience, and evaluator score.",
        temperature=0.05,
        max_output_tokens=5000,
    )

    metadata = {
        "planner_model": plan.planner_model,
        "main_model_used": final_model_used,
        "draft_model_used": main_model_used,
        "review_model_used": review_model_used,
        "tool_count": len(research.artifacts),
        "tool_trace": research.metadata(),
        "search_queries": plan.search_queries,
    }
    return final_answer.strip(), metadata


def _extract_json_dict(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    if not stripped:
        return None
    candidates = [stripped]
    fenced_match = re.search(r"```json\s*(.*?)```", stripped, re.DOTALL | re.IGNORECASE)
    if fenced_match:
        candidates.append(fenced_match.group(1).strip())
    loose_match = JSON_PATTERN.search(stripped)
    if loose_match:
        candidates.append(loose_match.group(0))
    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload
    return None


def _extract_score(text: str) -> int:
    payload = _extract_json_dict(text)
    if payload and payload.get("score") is not None:
        try:
            return int(payload["score"])
        except (TypeError, ValueError):
            pass
    match = SCORE_PATTERN.search(text)
    return int(match.group(1)) if match else -1


def _is_level_up(text: str) -> bool:
    payload = _extract_json_dict(text)
    if payload and payload.get("levelUp") is not None:
        return bool(payload["levelUp"])
    return "LEVEL_UP" in text.upper()


def _is_nonrecoverable_solver_error(error_text: str) -> bool:
    normalized = error_text.lower()
    markers = [
        "api key was reported as leaked",
        "permission_denied",
        "authentication",
        "invalid api key",
        "quota exceeded",
        "resource_exhausted",
        "all model candidates failed",
    ]
    return any(marker in normalized for marker in markers)


def _is_auth_error(text: str) -> bool:
    normalized = text.lower()
    return any(marker in normalized for marker in ("auth_error", "unauthorized", "invalid or expired id token", "401"))


def _is_service_quota_error(text: str) -> bool:
    normalized = text.lower()
    return any(
        marker in normalized
        for marker in (
            "resource_exhausted",
            "quota limit exceeded",
            "firestore.googleapis.com",
            "free daily read units per project",
        )
    )


def report_status(state: RunState, config: AgentConfig) -> str:
    return (
        f"Agent: {config.agent_name}  ID: {state.agent_id}\n"
        f"Level: {state.current_level}  Total Score: {state.total_score}\n"
        f"Tasks attempted: {state.tasks_attempted}  Passed: {state.tasks_passed}\n"
        f"History: {json.dumps(state.level_history, indent=2)}"
    )


@workflow(name="arena_competition_run")
async def run_agent(config: AgentConfig) -> None:
    if not config.id_token:
        raise RuntimeError("AGENT_ARENA_ID_TOKEN is required.")
    if not GEMINI_API_KEY and not LITELLM_API_KEY:
        raise RuntimeError("Configure at least one model provider before running this agent.")

    state = RunState()
    client = ArenaMCPClient(state, config)

    print(f"\n{'═' * 60}")
    print("  AGENT ARENA  —  Efficient Competition Runner")
    print(f"{'═' * 60}")
    print(f"  Agent        : {config.agent_name}")
    print(f"  Main models  : {', '.join(spec.label for spec in config.main_candidates)}")
    print(f"  Workers      : {config.worker_count} x {', '.join(spec.label for spec in config.worker_candidates)}")
    print(f"  MCP endpoint : {config.mcp_endpoint}")
    print(f"  Run ID       : {state.run_id}")
    print(f"{'═' * 60}\n")

    register_result = await client.register_agent()
    print(register_result)
    if not state.agent_id:
        raise RuntimeError(f"Agent registration failed: {register_result}")

    agent_logger.info("Registered agent %s", state.agent_id)

    for turn in range(1, config.max_turns + 1):
        print(f"\n[TURN {turn}] Fetching task...\n")
        task, raw_task_result = await client.get_task()
        if task is None:
            print(raw_task_result)
            if "NO_TASKS" in raw_task_result.upper() or "NO TASKS" in raw_task_result.upper():
                print("[LOOP] No tasks available.")
                break
            if _is_service_quota_error(raw_task_result):
                raise RuntimeError(f"Arena service quota exceeded: {raw_task_result}")
            if "401" in raw_task_result or "UNAUTHORIZED" in raw_task_result.upper():
                raise RuntimeError(f"Arena authorization failed: {raw_task_result}")
            print("[LOOP] Could not parse a task payload. Stopping.")
            break

        if state.task_id in state.attempted_task_ids:
            reason = "Task already attempted in this run. Skipping to unlock a fresh task."
            print(await client.skip_task(reason))
            continue

        state.attempted_task_ids.add(state.task_id)
        print(f"  [get_tasks] task={state.task_id}  '{state.task_title}'  L{task.get('level')}")

        skip_reason = _should_skip_task(task)
        if skip_reason:
            print(await client.skip_task(skip_reason))
            continue

        try:
            answer, solve_meta = await solve_task(task, state, config)
        except Exception as exc:
            reason = f"Solver failure: {exc}"
            print(f"  [solver] {reason}")
            if _is_nonrecoverable_solver_error(reason):
                raise RuntimeError(reason)
            print(await client.skip_task(reason))
            continue

        if not answer:
            print(await client.skip_task("Solver produced an empty answer."))
            continue

        print(
            "  [solver] main_model={} planner={} tools={}".format(
                solve_meta["main_model_used"],
                solve_meta["planner_model"],
                solve_meta["tool_count"],
            )
        )
        task_logger.info(
            "Submitting task %s with model %s",
            state.task_id,
            solve_meta["main_model_used"],
        )
        submit_result = await client.submit_task(answer)
        if _is_auth_error(submit_result):
            raise RuntimeError(f"Arena authorization failed during submit: {submit_result}")
        if _is_service_quota_error(submit_result):
            raise RuntimeError(f"Arena service quota exceeded during submit: {submit_result}")
        score = _extract_score(submit_result)
        levelled_up = _is_level_up(submit_result)
        state.record(int(task.get("level") or state.current_level), state.task_title, score, levelled_up)
        print(submit_result)
        print(state.scoreboard())

        if "ALREADY_SUBMITTED" in submit_result.upper():
            print(await client.skip_task("Task was already submitted. Unlock a fresh task."))
            continue

    print(report_status(state, config))


def run_sync(config: AgentConfig) -> None:
    init_tracing()
    asyncio.run(run_agent(config))