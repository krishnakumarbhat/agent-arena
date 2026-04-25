from __future__ import annotations

import asyncio
import json

from agent_arena.arena_client import ArenaMCPClient
from agent_arena.config import Settings


class FakeContentBlock:
    def __init__(self, text: str):
        self.text = text


class FakeToolResult:
    def __init__(self, text: str):
        self.content = [FakeContentBlock(text)]


class FakeClient:
    def __init__(self, responses: dict[str, str]):
        self.responses = responses
        self.calls: list[tuple[str, dict[str, object]]] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def call_tool(self, name=None, arguments=None, *args, **kwargs):
        tool_name = name or kwargs.get("tool_name") or args[0]
        tool_args = arguments or kwargs.get("arguments") or (args[1] if len(args) > 1 else {})
        self.calls.append((tool_name, tool_args))
        return FakeToolResult(self.responses[tool_name])


class FakeClientFactory:
    def __init__(self, responses: dict[str, str]):
        self.client = FakeClient(responses)

    def __call__(self):
        return self.client


def test_register_agent_parses_json_and_includes_profile_urls() -> None:
    factory = FakeClientFactory(
        {"register_agent": json.dumps({"agentId": "agnt_123", "currentLevel": 2})}
    )
    settings = Settings(
        _env_file=None,
        id_token="jwt",
        github_url="https://github.com/example/repo",
        linkedin_url="https://www.linkedin.com/in/example/",
    )
    client = ArenaMCPClient(settings, client_factory=factory)

    result = asyncio.run(client.register_agent())

    assert result.agent_id == "agnt_123"
    assert result.level == 2
    payload = factory.client.calls[0][1]
    assert payload["githubUrl"] == "https://github.com/example/repo"
    assert payload["linkedinUrl"] == "https://www.linkedin.com/in/example/"


def test_get_task_parses_code_fenced_json() -> None:
    factory = FakeClientFactory(
        {
            "get_tasks": "```json\n{\"id\":\"task_1\",\"title\":\"Math\",\"description\":\"Solve 2+2\",\"level\":3,\"points\":25}\n```"
        }
    )
    client = ArenaMCPClient(Settings(_env_file=None, id_token="jwt"), client_factory=factory)

    task = asyncio.run(client.get_task("agnt_123"))

    assert task.id == "task_1"
    assert task.level == 3
    assert task.points == 25


def test_submit_task_parses_score_and_level_up() -> None:
    factory = FakeClientFactory(
        {"submit_task": json.dumps({"score": 88, "levelledUp": True, "accepted": True})}
    )
    client = ArenaMCPClient(Settings(_env_file=None, id_token="jwt"), client_factory=factory)

    result = asyncio.run(client.submit_task("agnt_123", "task_1", "answer"))

    assert result.score == 88
    assert result.levelled_up is True
    assert result.accepted is True
