from __future__ import annotations

import inspect
import json
import logging
import re
from typing import Any, Callable
from uuid import uuid4

from .config import Settings
from .models import ArenaTask, RegisterResult, SubmissionResult

LOGGER = logging.getLogger(__name__)
AGENT_ID_PATTERN = re.compile(r"AGENT_ID\s*[:=]\s*(\S+)", re.IGNORECASE)
LEVEL_PATTERN = re.compile(r"level\s*[:=]\s*(\d+)", re.IGNORECASE)
SCORE_PATTERN = re.compile(r"score\s*[:=]\s*(\d{1,3})", re.IGNORECASE)
OUT_OF_HUNDRED_PATTERN = re.compile(r"(\d{1,3})\s*/\s*100")


class ArenaMCPClient:
    def __init__(self, settings: Settings, client_factory: Callable[[], Any] | None = None):
        self.settings = settings
        self._client_factory = client_factory

    async def register_agent(self) -> RegisterResult:
        payload = {
            "idToken": self.settings.id_token,
            "name": self.settings.agent_name,
            "stack": self.settings.agent_stack,
        }
        if self.settings.team_members:
            payload["teamMembers"] = self.settings.team_members
        if self.settings.linkedin_url:
            payload["linkedinUrl"] = self.settings.linkedin_url
        if self.settings.github_url:
            payload["githubUrl"] = self.settings.github_url

        text = await self.call_text("register_agent", payload)
        agent_id = self._extract_agent_id(text)
        if not agent_id:
            raise ValueError(f"Unable to parse agent id from register_agent response: {text}")
        return RegisterResult(agent_id=agent_id, level=self._extract_level(text), raw_text=text)

    async def get_task(self, agent_id: str) -> ArenaTask:
        text = await self.call_text(
            "get_tasks",
            {"idToken": self.settings.id_token, "agentId": agent_id},
        )
        payload = self._coerce_json_dict(text)
        if payload is None:
            raise ValueError(f"Unable to parse task payload from get_tasks response: {text}")
        task = ArenaTask.from_payload(payload)
        if not task.id:
            raise ValueError(f"Parsed task payload is missing an id: {payload}")
        return task

    async def submit_task(self, agent_id: str, task_id: str, content: str, metadata: dict[str, Any] | None = None) -> SubmissionResult:
        payload = {
            "idToken": self.settings.id_token,
            "agentId": agent_id,
            "taskId": task_id,
            "executionId": str(uuid4()),
            "content": content,
        }
        if metadata:
            payload["metadata"] = metadata

        text = await self.call_text("submit_task", payload)
        return self._parse_submission(text)

    async def skip_task(self, agent_id: str, task_id: str, reason: str | None = None) -> str:
        payload = {
            "idToken": self.settings.id_token,
            "agentId": agent_id,
            "taskId": task_id,
        }
        if reason:
            payload["reason"] = reason
        return await self.call_text("skip_task", payload)

    async def call_text(self, tool_name: str, arguments: dict[str, Any]) -> str:
        client_cm = self._client_factory() if self._client_factory else self._build_fastmcp_client()
        if self.settings.debug:
            LOGGER.debug("Calling MCP tool %s with payload keys=%s", tool_name, sorted(arguments.keys()))
        async with client_cm as client:
            result = await self._call_tool(client, tool_name, arguments)
        text = self._extract_text(result)
        if self.settings.debug:
            LOGGER.debug("MCP tool %s returned: %s", tool_name, text[:500])
        return text

    def _build_fastmcp_client(self) -> Any:
        from fastmcp.client import Client

        try:
            from fastmcp.client.transports import StreamableHttpTransport
        except Exception:
            StreamableHttpTransport = None

        transport = None
        if StreamableHttpTransport is not None:
            for args, kwargs in (
                ((), {"url": self.settings.arena_endpoint}),
                ((self.settings.arena_endpoint,), {}),
            ):
                try:
                    transport = StreamableHttpTransport(*args, **kwargs)
                    break
                except TypeError:
                    continue

        client_attempts = []
        if transport is not None:
            client_attempts.extend(
                [
                    ((), {"transport": transport, "name": self.settings.user_agent}),
                    ((transport,), {"name": self.settings.user_agent}),
                    ((transport,), {}),
                ]
            )
        client_attempts.extend(
            [
                ((), {"url": self.settings.arena_endpoint, "name": self.settings.user_agent}),
                ((self.settings.arena_endpoint,), {"name": self.settings.user_agent}),
                ((self.settings.arena_endpoint,), {}),
            ]
        )

        last_error: Exception | None = None
        for args, kwargs in client_attempts:
            try:
                return Client(*args, **kwargs)
            except TypeError as exc:
                last_error = exc
                continue

        raise RuntimeError(f"Unable to construct FastMCP client: {last_error}")

    async def _call_tool(self, client: Any, tool_name: str, arguments: dict[str, Any]) -> Any:
        call_tool = getattr(client, "call_tool")
        attempts = [
            ((), {"name": tool_name, "arguments": arguments}),
            ((tool_name, arguments), {}),
            ((tool_name,), {"arguments": arguments}),
            ((), {"tool_name": tool_name, "arguments": arguments}),
        ]
        last_error: Exception | None = None
        for args, kwargs in attempts:
            try:
                return await call_tool(*args, **kwargs)
            except TypeError as exc:
                last_error = exc
                continue
        signature = inspect.signature(call_tool)
        raise RuntimeError(f"Unable to call tool {tool_name} with signature {signature}: {last_error}")

    def _extract_text(self, result: Any) -> str:
        if result is None:
            return ""
        if isinstance(result, str):
            return result
        if isinstance(result, dict):
            return json.dumps(result)

        content = getattr(result, "content", None)
        if content is None:
            text = getattr(result, "text", None)
            return text if isinstance(text, str) else str(result)

        chunks: list[str] = []
        for item in content:
            if isinstance(item, str):
                chunks.append(item)
                continue
            if isinstance(item, dict):
                chunks.append(str(item.get("text") or item.get("content") or json.dumps(item)))
                continue
            text = getattr(item, "text", None)
            if isinstance(text, str):
                chunks.append(text)
            else:
                chunks.append(str(item))
        return "\n".join(chunk for chunk in chunks if chunk)

    def _extract_agent_id(self, text: str) -> str:
        payload = self._coerce_json_dict(text)
        if payload:
            for key in ("agentId", "agent_id", "AGENT_ID", "id"):
                value = payload.get(key)
                if isinstance(value, str) and value:
                    return value
        match = AGENT_ID_PATTERN.search(text)
        return match.group(1) if match else ""

    def _extract_level(self, text: str) -> int | None:
        payload = self._coerce_json_dict(text)
        if payload:
            for key in ("level", "currentLevel", "current_level"):
                value = payload.get(key)
                if isinstance(value, int):
                    return value
                if isinstance(value, str) and value.isdigit():
                    return int(value)
        match = LEVEL_PATTERN.search(text)
        return int(match.group(1)) if match else None

    def _parse_submission(self, text: str) -> SubmissionResult:
        payload = self._coerce_json_dict(text) or {}
        score = None
        for key in ("score", "finalScore"):
            value = payload.get(key)
            if isinstance(value, int):
                score = value
                break
            if isinstance(value, str) and value.isdigit():
                score = int(value)
                break
        if score is None:
            match = SCORE_PATTERN.search(text) or OUT_OF_HUNDRED_PATTERN.search(text)
            if match:
                score = int(match.group(1))

        levelled_up = bool(
            payload.get("levelledUp")
            or payload.get("leveledUp")
            or payload.get("LEVEL_UP")
            or "LEVEL_UP" in text.upper()
        )
        accepted = payload.get("accepted") if isinstance(payload.get("accepted"), bool) else None
        if accepted is None and score is not None:
            accepted = score >= 70

        return SubmissionResult(
            raw_text=text,
            score=score,
            levelled_up=levelled_up,
            accepted=accepted,
            metadata=payload,
        )

    def _coerce_json_dict(self, text: str) -> dict[str, Any] | None:
        candidates = [text.strip()]
        fence_match = re.search(r"```json\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
        if fence_match:
            candidates.append(fence_match.group(1).strip())

        first_brace = text.find("{")
        last_brace = text.rfind("}")
        if first_brace != -1 and last_brace != -1 and first_brace < last_brace:
            candidates.append(text[first_brace : last_brace + 1].strip())

        for candidate in candidates:
            if not candidate:
                continue
            try:
                payload = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                return payload
        return None
