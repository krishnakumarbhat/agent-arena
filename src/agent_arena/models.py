from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


class RegisterResult(BaseModel):
    agent_id: str
    level: int | None = None
    raw_text: str = ""


class ArenaTask(BaseModel):
    id: str
    title: str = ""
    description: str = ""
    level: int = 1
    points: int | None = None
    raw_payload: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "ArenaTask":
        task_payload = payload.get("task") if isinstance(payload.get("task"), dict) else payload
        return cls(
            id=str(task_payload.get("id", "")),
            title=str(task_payload.get("title", "")),
            description=str(task_payload.get("description", "")),
            level=int(task_payload.get("level", 1) or 1),
            points=int(task_payload["points"]) if task_payload.get("points") is not None else None,
            raw_payload=dict(task_payload),
        )


class SubmissionResult(BaseModel):
    raw_text: str
    score: int | None = None
    levelled_up: bool = False
    accepted: bool | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class SolveResult(BaseModel):
    answer: str = ""
    used_tools: list[str] = Field(default_factory=list)
    trace: list[str] = Field(default_factory=list)
    skip: bool = False
    skip_reason: str | None = None


class AttemptRecord(BaseModel):
    task_id: str
    title: str
    level: int
    submitted: bool
    score: int | None = None
    levelled_up: bool = False
    used_tools: list[str] = Field(default_factory=list)


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: str = "{}"


class ChatResponse(BaseModel):
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)


@dataclass
class RunState:
    run_id: str = field(default_factory=lambda: str(uuid4()))
    agent_id: str = ""
    current_task_id: str = ""
    current_level: int = 1
    total_score: int = 0
    tasks_attempted: int = 0
    history: list[AttemptRecord] = field(default_factory=list)

    def record(self, task: ArenaTask, solve_result: SolveResult, submitted: bool, score: int | None, levelled_up: bool) -> None:
        self.tasks_attempted += 1
        if score is not None:
            self.total_score += score
        if levelled_up:
            self.current_level = max(self.current_level, task.level + 1)
        self.history.append(
            AttemptRecord(
                task_id=task.id,
                title=task.title,
                level=task.level,
                submitted=submitted,
                score=score,
                levelled_up=levelled_up,
                used_tools=list(solve_result.used_tools),
            )
        )

    @property
    def average_score(self) -> float:
        scored_attempts = [attempt.score for attempt in self.history if attempt.score is not None]
        if not scored_attempts:
            return 0.0
        return sum(scored_attempts) / len(scored_attempts)
