from __future__ import annotations

import asyncio

from agent_arena.config import Settings
from agent_arena.helper_tools import HelperToolbox


class FakeHttpResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self):
        return self._payload


class FakeHttpClient:
    def __init__(self, payload):
        self.payload = payload

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def get(self, url, params=None):
        return FakeHttpResponse(self.payload)


def test_calculate_handles_exact_math() -> None:
    tools = HelperToolbox(Settings(_env_file=None))

    result = tools.calculate("sqrt(81) + 2**3")

    assert result == "Result: 17.0"


def test_run_python_returns_stdout() -> None:
    tools = HelperToolbox(Settings(_env_file=None, python_timeout_seconds=5))

    result = asyncio.run(tools.run_python("print(sum(range(5)))"))

    assert "exit_code=0" in result
    assert "stdout:\n10" in result


def test_web_search_formats_duckduckgo_payload() -> None:
    payload = {
        "Heading": "Agent Arena",
        "AbstractText": "A benchmark for autonomous agents.",
        "RelatedTopics": [
            {"Text": "Model Context Protocol based competition."},
            {"Text": "Tasks are scored out of 100."},
        ],
    }
    tools = HelperToolbox(
        Settings(_env_file=None),
        http_client_factory=lambda: FakeHttpClient(payload),
    )

    result = asyncio.run(tools.web_search("agent arena"))

    assert "Heading: Agent Arena" in result
    assert "Abstract: A benchmark for autonomous agents." in result
    assert "- Model Context Protocol based competition." in result
