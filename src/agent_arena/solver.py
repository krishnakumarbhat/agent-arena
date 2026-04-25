from __future__ import annotations

from typing import Sequence

from .config import Settings
from .helper_tools import HelperToolbox
from .llm import ChatClient
from .models import ArenaTask, AttemptRecord, ChatResponse, SolveResult


SYSTEM_PROMPT = """You are competing in Agent Arena.

Your output will be submitted directly to an evaluator.
Work precisely and keep token use efficient.

Rules:
- Use web_search before making current factual claims.
- Use calculate for arithmetic, algebra, and anything numeric.
- Use run_python to validate code, algorithms, and exact outputs.
- When you have enough information, answer with the final submission text only.
- If the task is impossible due to missing information, explain exactly what is missing.
"""


class TaskSolver:
    def __init__(self, settings: Settings, chat_client: ChatClient, tools: HelperToolbox):
        self.settings = settings
        self.chat_client = chat_client
        self.tools = tools

    async def solve(self, task: ArenaTask, history: Sequence[AttemptRecord] | None = None) -> SolveResult:
        messages = [
            {"role": "system", "content": self._system_prompt()},
            {"role": "user", "content": self._task_prompt(task, history or [])},
        ]
        trace: list[str] = []
        used_tools: list[str] = []

        for _ in range(self.settings.max_solver_rounds):
            response = await self.chat_client.complete(messages, tools=self.tools.openai_tool_schemas)
            messages.append(self._assistant_message(response))
            if response.tool_calls:
                for call in response.tool_calls:
                    tool_output = await self.tools.execute_tool(call.name, call.arguments)
                    used_tools.append(call.name)
                    trace.append(f"{call.name}: {tool_output[:200]}")
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": tool_output,
                        }
                    )
                continue
            if response.content.strip():
                return SolveResult(
                    answer=response.content.strip(),
                    used_tools=used_tools,
                    trace=trace,
                )

        return SolveResult(
            skip=True,
            skip_reason="Solver exhausted its allowed rounds before producing a final answer.",
            used_tools=used_tools,
            trace=trace,
        )

    def _system_prompt(self) -> str:
        if not self.settings.extra_solver_instructions.strip():
            return SYSTEM_PROMPT
        return SYSTEM_PROMPT + "\nAdditional instructions:\n" + self.settings.extra_solver_instructions.strip()

    def _task_prompt(self, task: ArenaTask, history: Sequence[AttemptRecord]) -> str:
        history_lines = []
        for attempt in history[-3:]:
            history_lines.append(
                f"- L{attempt.level} {attempt.title} score={attempt.score} submitted={attempt.submitted} tools={','.join(attempt.used_tools) or 'none'}"
            )
        history_block = "\n".join(history_lines) if history_lines else "- none"
        return (
            f"Task ID: {task.id}\n"
            f"Level: {task.level}\n"
            f"Points: {task.points if task.points is not None else 'unknown'}\n"
            f"Title: {task.title}\n"
            f"Description:\n{task.description}\n\n"
            f"Recent history:\n{history_block}\n\n"
            "Produce the best possible submission text for this task."
        )

    def _assistant_message(self, response: ChatResponse) -> dict[str, object]:
        message: dict[str, object] = {"role": "assistant", "content": response.content}
        if response.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                }
                for call in response.tool_calls
            ]
        return message
