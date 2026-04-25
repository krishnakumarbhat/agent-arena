from __future__ import annotations

import asyncio

from agent_arena.config import Settings
from agent_arena.helper_tools import HelperToolbox
from agent_arena.models import ArenaTask, ChatResponse, ToolCall
from agent_arena.solver import TaskSolver


class FakeChatClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    async def complete(self, messages, tools=None):
        self.calls.append({"messages": messages, "tools": tools})
        return self.responses.pop(0)


def test_solver_executes_tool_call_and_returns_final_answer() -> None:
    settings = Settings(_env_file=None, max_solver_rounds=3)
    chat_client = FakeChatClient(
        [
            ChatResponse(
                tool_calls=[
                    ToolCall(id="tool_1", name="calculate", arguments='{"expression":"(2+3)*4"}')
                ]
            ),
            ChatResponse(content="The correct answer is 20."),
        ]
    )
    solver = TaskSolver(settings, chat_client=chat_client, tools=HelperToolbox(settings))
    task = ArenaTask(id="task_1", title="Math", description="What is (2+3)*4?", level=1)

    result = asyncio.run(solver.solve(task))

    assert result.answer == "The correct answer is 20."
    assert result.used_tools == ["calculate"]
    assert result.trace[0].startswith("calculate: Result: 20")
