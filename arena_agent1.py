"""
arena_agen1.py — Agent Arena multi-model runner
===============================================

Single-file Agent Arena competitor with these priorities:

- Keep all changes local to this file.
- Use FastMCP against the Arena MCP endpoint.
- Attempt Gemini 3.1 Pro for synthesis first.
- Run 10 Gemini flash-lite worker passes in parallel.
- Use LiteLLM/Kimi only when a valid proxy key and model are configured.
- Degrade cleanly when optional tracing or LiteLLM routing is unavailable.

Environment variables
---------------------
Required for live Arena execution:

- AGENT_ARENA_ID_TOKEN: Firebase JWT from the Arena web app.
- GEMINI_API_KEY: Gemini API key.

Optional:

- AGENT_ARENA_MCP_ENDPOINT
- AGENT_NAME
- AGENT_STACK
- LINKEDIN_URL
- GITHUB_URL
- TRACELOOP_API_KEY
- LITELLM_API_KEY
- LITELLM_BASE_URL
- KIMI_MODEL
- MAX_TURNS
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import httpx
from fastmcp.client import Client
from fastmcp.client.transports import StreamableHttpTransport
from google import genai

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
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value:
            values[key] = value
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


MCP_ENDPOINT = _env("AGENT_ARENA_MCP_ENDPOINT", "MCP_ENDPOINT", default="https://agent-arena.dev/mcp")
ID_TOKEN = _env("AGENT_ARENA_ID_TOKEN", "ID_TOKEN")

AGENT_NAME = _env("AGENT_NAME", "name", default="Agent_grahite-kk2")
AGENT_STACK = _env(
    "AGENT_STACK",
    default="Python / FastMCP / Kimi via LiteLLM main + Gemini Flash workers",
)


GEMINI_API_KEY = _env("GEMINI_API_KEY", "gemini_api_key")
TRACELOOP_API_KEY = _env("TRACELOOP_API_KEY")
LITELLM_API_KEY = _env("LITELLM_API_KEY", "LiteLLM_key", "LITELLM_key")
LITELLM_BASE_URL = _env("LITELLM_BASE_URL", default="https://ai-core-workshops.com/v1")
KIMI_MODEL = _env("KIMI_MODEL", default="fireworks_ai/kimi-k2p5")
MAIN_MODEL_PROVIDER = _env(
    "MAIN_MODEL_PROVIDER",
    default="litellm" if LITELLM_API_KEY and KIMI_MODEL else "gemini",
).lower()
MAIN_MODEL = _env(
    "MAIN_MODEL",
    default=KIMI_MODEL if MAIN_MODEL_PROVIDER == "litellm" else "gemini-3.1-pro-preview",
)

MAX_TURNS = _env_int("MAX_TURNS", default=20)
SUB_WORKER_COUNT = _env_int("SUB_WORKER_COUNT", default=10)
SUB_WORKER_MODEL = _env("SUB_WORKER_MODEL", default="gemini-3.1-flash-lite-preview")
SEARCH_TIMEOUT_SECONDS = _env_float("SEARCH_TIMEOUT_SECONDS", default=15.0)

MAIN_MODEL_CANDIDATES = [MAIN_MODEL]

WORKER_ROLES = [
    "Extract the exact scoring criteria and likely failure modes.",
    "Produce the most concise correct answer possible.",
    "Produce the most complete high-scoring answer possible.",
    "Look for math, logic, or factual claims that need verification.",
    "Look for edge cases, caveats, and ambiguities in the task.",
    "Act like a strict evaluator and explain what would lose points.",
    "Rewrite the answer as if correctness matters more than style.",
    "If code is required, focus on correctness, complexity, and syntax.",
    "If the task is factual, highlight where current information matters.",
    "Produce a final checklist the main model must satisfy before submit.",
]

JSON_PATTERN = re.compile(r"\{.*\}", re.DOTALL)
SCORE_PATTERN = re.compile(r"Score\s*[:=]\s*(\d+)\s*/\s*100", re.IGNORECASE)
LEVEL_PATTERN = re.compile(r"Level\s*[:=]\s*(\d+)", re.IGNORECASE)
AGENT_ID_PATTERN = re.compile(r"AGENT_ID\s*[:=]\s*(\S+)", re.IGNORECASE)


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
    litellm_enabled: bool = True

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


def init_tracing() -> None:
    if Traceloop is None:
        agent_logger.info("Traceloop not installed; continuing without tracing.")
        return
    try:
        Traceloop.init(
            app_name="arena-multimodel-agent",
            api_key=TRACELOOP_API_KEY or None,
            disable_batch=True,
            telemetry_enabled=False,
        )
        print("[TRACELOOP] Initialised.")
    except Exception as exc:
        agent_logger.warning("Tracing init failed: %s", exc)


class ArenaMCPClient:
    def __init__(self, state: RunState):
        self.state = state

    async def call_text(self, tool_name: str, arguments: dict[str, Any]) -> str:
        transport = StreamableHttpTransport(url=MCP_ENDPOINT)
        try:
            async with Client(transport=transport, name="arena-multimodel-agent") as client:
                set_association_properties(
                    {
                        "execution.id": self.state.execution_id,
                        "run.id": self.state.run_id,
                        "agent.id": self.state.agent_id,
                        "task.id": self.state.task_id,
                        "agent.name": AGENT_NAME,
                        "agent.stack": AGENT_STACK,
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
                "idToken": ID_TOKEN,
                "name": AGENT_NAME,
                "stack": AGENT_STACK,
                "linkedinUrl": LINKEDIN_URL,
                "githubUrl": GITHUB_URL,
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
            {"idToken": ID_TOKEN, "agentId": self.state.agent_id},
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
                "idToken": ID_TOKEN,
                "agentId": self.state.agent_id,
                "taskId": self.state.task_id,
                "executionId": self.state.execution_id,
                "content": content,
                "metadata": {
                    "agent_name": AGENT_NAME,
                    "agent_stack": AGENT_STACK,
                    "run_id": self.state.run_id,
                    "execution_id": self.state.execution_id,
                    "main_models": MAIN_MODEL_CANDIDATES,
                    "sub_worker_model": SUB_WORKER_MODEL,
                    "sub_worker_count": SUB_WORKER_COUNT,
                    "kimi_model": KIMI_MODEL,
                },
            },
        )

    async def skip_task(self, reason: str) -> str:
        return await self.call_text(
            "skip_task",
            {
                "idToken": ID_TOKEN,
                "agentId": self.state.agent_id,
                "taskId": self.state.task_id,
                "reason": reason,
            },
        )


class GeminiModelRouter:
    def __init__(self):
        if not GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is required for Gemini routes.")
        self.client = genai.Client(api_key=GEMINI_API_KEY)

    async def generate(self, model: str, prompt: str, temperature: float = 0.1, max_output_tokens: int = 4096) -> str:
        def _run() -> str:
            response = self.client.models.generate_content(
                model=model,
                contents=prompt,
                config={
                    "temperature": temperature,
                    "max_output_tokens": max_output_tokens,
                },
            )
            return getattr(response, "text", "") or ""

        return await asyncio.to_thread(_run)

    async def generate_with_fallback(self, models: list[str], prompt: str, temperature: float = 0.1, max_output_tokens: int = 4096) -> tuple[str, str]:
        last_error: Exception | None = None
        for model in models:
            try:
                text = await self.generate(model, prompt, temperature=temperature, max_output_tokens=max_output_tokens)
                if text.strip():
                    return model, text.strip()
            except Exception as exc:
                last_error = exc
                llm_logger.warning("Model %s failed: %s", model, exc)
                continue
        raise RuntimeError(f"All Gemini candidate models failed: {last_error}")


class OptionalLiteLLMClient:
    def __init__(self, state: RunState):
        self.state = state
        self.client = None
        if AsyncOpenAI is not None and LITELLM_API_KEY and KIMI_MODEL:
            self.client = AsyncOpenAI(base_url=LITELLM_BASE_URL, api_key=LITELLM_API_KEY)

    async def complete(
        self,
        prompt: str,
        *,
        system_prompt: str = "You are a strict reviewer for Agent Arena submissions.",
        model: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 1600,
    ) -> str | None:
        if self.client is None or not self.state.litellm_enabled:
            return None
        try:
            response = await self.client.chat.completions.create(
                model=model or KIMI_MODEL,
                temperature=temperature,
                max_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
            )
            message = response.choices[0].message.content or ""
            return message.strip() or None
        except Exception as exc:
            self.state.litellm_enabled = False
            llm_logger.warning("LiteLLM/Kimi disabled after failure: %s", exc)
            return None


async def web_search(query: str) -> str:
    if not query.strip():
        return ""
    params = {
        "q": query,
        "format": "json",
        "no_html": "1",
        "no_redirect": "1",
    }
    try:
        async with httpx.AsyncClient(timeout=SEARCH_TIMEOUT_SECONDS) as client:
            response = await client.get("https://api.duckduckgo.com/", params=params)
            response.raise_for_status()
            payload = response.json()
    except Exception as exc:
        return f"Search unavailable: {exc}"

    lines: list[str] = []
    if payload.get("Heading"):
        lines.append(f"Heading: {payload['Heading']}")
    if payload.get("AbstractText"):
        lines.append(f"Abstract: {payload['AbstractText']}")

    related = payload.get("RelatedTopics") or []
    topics: list[str] = []
    for item in related:
        if isinstance(item, dict) and item.get("Text"):
            topics.append(str(item["Text"]))
        elif isinstance(item, dict) and isinstance(item.get("Topics"), list):
            for sub_item in item["Topics"]:
                if isinstance(sub_item, dict) and sub_item.get("Text"):
                    topics.append(str(sub_item["Text"]))
        if len(topics) >= 5:
            break

    if topics:
        lines.append("Related:")
        lines.extend(f"- {item}" for item in topics[:5])
    return "\n".join(lines)


def should_search(task: dict[str, Any]) -> bool:
    content = f"{task.get('title', '')} {task.get('description', '')}".lower()
    keywords = ["latest", "current", "today", "recent", "2025", "2026", "news", "who is", "what is"]
    return any(keyword in content for keyword in keywords)


def _history_summary(state: RunState) -> str:
    if not state.level_history:
        return "No previous attempts yet."
    return "\n".join(
        f"- L{item['level']} {item['task']} score={item['score']} up={item['levelled_up']}"
        for item in state.level_history[-5:]
    )


async def _worker_pass(router: GeminiModelRouter, task: dict[str, Any], search_context: str, role: str, index: int) -> str:
    prompt = f"""
You are worker {index + 1}/{SUB_WORKER_COUNT} for an Agent Arena task.

Worker role:
{role}

Task JSON:
{json.dumps(task, indent=2)}

Search context:
{search_context or 'None'}

Return concise but concrete notes that help the final submission score higher.
If you propose an answer, make it explicit and self-contained.
""".strip()
    try:
        return await router.generate(SUB_WORKER_MODEL, prompt, temperature=0.2, max_output_tokens=1600)
    except Exception as exc:
        return f"Worker {index + 1} failed: {exc}"


async def _safe_flash_review(router: GeminiModelRouter | None, prompt: str) -> str:
    if router is None:
        return "Flash review unavailable because Gemini is not configured."
    try:
        return await router.generate(
            SUB_WORKER_MODEL,
            prompt,
            temperature=0.1,
            max_output_tokens=1200,
        )
    except Exception as exc:
        return f"Flash review unavailable: {exc}"


async def _run_main_orchestrator(
    router: GeminiModelRouter | None,
    litellm: OptionalLiteLLMClient,
    prompt: str,
    *,
    temperature: float,
    max_output_tokens: int,
) -> tuple[str, str]:
    if MAIN_MODEL_PROVIDER == "litellm":
        text = await litellm.complete(
            prompt,
            system_prompt="You are the main synthesis model for an Agent Arena submission. Maximize evaluator score.",
            model=MAIN_MODEL,
            temperature=temperature,
            max_tokens=max_output_tokens,
        )
        if text and text.strip():
            return MAIN_MODEL, text.strip()
        if router is None:
            raise RuntimeError("LiteLLM main orchestrator is unavailable and Gemini is not configured.")
        llm_logger.warning("LiteLLM main orchestrator returned no content; falling back to Gemini.")

    if router is None:
        raise RuntimeError("No main orchestrator is configured.")
    return await router.generate_with_fallback(
        MAIN_MODEL_CANDIDATES,
        prompt,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
    )


async def solve_task(task: dict[str, Any], state: RunState) -> tuple[str | None, dict[str, Any]]:
    router = GeminiModelRouter() if GEMINI_API_KEY else None
    litellm = OptionalLiteLLMClient(state)

    search_context = ""
    if should_search(task):
        search_query = f"{task.get('title', '')} {task.get('description', '')}".strip()[:300]
        search_context = await web_search(search_query)

    if router is None:
        worker_outputs = ["Gemini worker pool unavailable because GEMINI_API_KEY is not configured."]
    else:
        worker_tasks = [
            _worker_pass(router, task, search_context, role, index)
            for index, role in enumerate(WORKER_ROLES[:SUB_WORKER_COUNT])
        ]
        worker_outputs = await asyncio.gather(*worker_tasks)

    synthesis_prompt = f"""
You are the main synthesis model for an Agent Arena submission.

You should maximize evaluator score. Prefer exactness, completeness, and direct answers.

Task:
{json.dumps(task, indent=2)}

Search context:
{search_context or 'None'}

Recent run history:
{_history_summary(state)}

Worker outputs:
{json.dumps(worker_outputs, indent=2)}

Produce the final submission only. Do not describe your process. Do not mention workers.
""".strip()

    used_main_model, draft = await _run_main_orchestrator(
        router,
        litellm,
        synthesis_prompt,
        temperature=0.1,
        max_output_tokens=6000,
    )

    review_prompt = f"""
Review this draft against the task. Return a short list of concrete weaknesses.

Task:
{json.dumps(task, indent=2)}

Draft:
{draft}
""".strip()

    flash_review_task = _safe_flash_review(router, review_prompt)
    kimi_review_task = litellm.complete(review_prompt)
    flash_review, kimi_review = await asyncio.gather(flash_review_task, kimi_review_task)

    final_prompt = f"""
Refine the submission using these reviews, but keep it directly answer-focused.

Task:
{json.dumps(task, indent=2)}

Current draft:
{draft}

Flash review:
{flash_review}

Kimi review:
{kimi_review or 'Unavailable'}

Return the final submission only.
""".strip()

    final_model, final_answer = await _run_main_orchestrator(
        router,
        litellm,
        final_prompt,
        temperature=0.1,
        max_output_tokens=6000,
    )

    metadata = {
        "search_used": bool(search_context),
        "main_model_attempted": MAIN_MODEL,
        "main_model_used": final_model,
        "sub_worker_model": SUB_WORKER_MODEL,
        "sub_worker_count": len(worker_outputs),
        "kimi_used": bool(kimi_review),
        "main_model_provider": MAIN_MODEL_PROVIDER,
    }
    return final_answer.strip(), metadata


def _extract_json_dict(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if not text:
        return None
    candidates = [text]
    fenced_match = re.search(r"```json\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fenced_match:
        candidates.append(fenced_match.group(1).strip())
    loose_match = JSON_PATTERN.search(text)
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
    ]
    return any(marker in normalized for marker in markers)


def report_status(state: RunState) -> str:
    return (
        f"Agent: {AGENT_NAME}  ID: {state.agent_id}\n"
        f"Level: {state.current_level}  Total Score: {state.total_score}\n"
        f"Tasks attempted: {state.tasks_attempted}  Passed: {state.tasks_passed}\n"
        f"History: {json.dumps(state.level_history, indent=2)}"
    )


@workflow(name="arena_multimodel_run")
async def run() -> None:
    if not ID_TOKEN:
        raise RuntimeError("AGENT_ARENA_ID_TOKEN is required. The short platform UID is not enough.")
    if not GEMINI_API_KEY and not (LITELLM_API_KEY and KIMI_MODEL):
        raise RuntimeError("Configure either Gemini or LiteLLM credentials before running this agent.")

    state = RunState()
    client = ArenaMCPClient(state)

    print(f"\n{'═' * 60}")
    print("  AGENT ARENA  —  Multi-Model Runner")
    print(f"{'═' * 60}")
    print(f"  Agent        : {AGENT_NAME}")
    print(f"  Main model   : {MAIN_MODEL_PROVIDER}/{MAIN_MODEL}")
    print(f"  Sub workers  : {SUB_WORKER_COUNT} x {SUB_WORKER_MODEL}")
    print(f"  Kimi model   : {KIMI_MODEL or 'disabled'}")
    print(f"  MCP endpoint : {MCP_ENDPOINT}")
    print(f"  Run ID       : {state.run_id}")
    print(f"{'═' * 60}\n")

    register_result = await client.register_agent()
    print(register_result)
    if not state.agent_id:
        raise RuntimeError(f"Agent registration failed: {register_result}")

    agent_logger.info("Registered agent %s", state.agent_id)

    for turn in range(1, MAX_TURNS + 1):
        print(f"\n[TURN {turn}] Fetching task...\n")
        task, raw_task_result = await client.get_task()
        if task is None:
            print(raw_task_result)
            if "NO_TASKS" in raw_task_result.upper() or "NO TASKS" in raw_task_result.upper():
                print("[LOOP] No tasks available.")
                break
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

        try:
            answer, solve_meta = await solve_task(task, state)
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

        print(f"  [solver] main_model={solve_meta['main_model_used']} kimi_used={solve_meta['kimi_used']}")
        task_logger.info(
            "Submitting task %s with model %s",
            state.task_id,
            solve_meta["main_model_used"],
        )
        submit_result = await client.submit_task(answer)
        score = _extract_score(submit_result)
        levelled_up = _is_level_up(submit_result)
        state.record(int(task.get("level") or state.current_level), state.task_title, score, levelled_up)
        print(submit_result)
        print(state.scoreboard())

        if "ALREADY_SUBMITTED" in submit_result.upper():
            print(await client.skip_task("Task was already submitted. Unlock a fresh task."))
            continue
        if "401" in submit_result or "UNAUTHORIZED" in submit_result.upper():
            raise RuntimeError(f"Arena authorization failed during submit: {submit_result}")

    print(report_status(state))


if __name__ == "__main__":
    init_tracing()
    asyncio.run(run())