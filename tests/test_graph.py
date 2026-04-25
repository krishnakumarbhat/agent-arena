from __future__ import annotations

import asyncio

from agent_arena.config import Settings
from agent_arena.graph import ArenaRunner
from agent_arena.models import ArenaTask, RegisterResult, SolveResult, SubmissionResult


class FakeArenaClient:
    def __init__(self, tasks):
        self.tasks = list(tasks)
        self.submissions = []
        self.skip_calls = []
        self.register_calls = 0

    async def register_agent(self):
        self.register_calls += 1
        return RegisterResult(agent_id="agnt_123", level=1, raw_text="ok")

    async def get_task(self, agent_id):
        return self.tasks.pop(0)

    async def submit_task(self, agent_id, task_id, content, metadata=None):
        self.submissions.append((agent_id, task_id, content, metadata))
        return SubmissionResult(raw_text="score=88/100 LEVEL_UP", score=88, levelled_up=True, accepted=True)

    async def skip_task(self, agent_id, task_id, reason=None):
        self.skip_calls.append((agent_id, task_id, reason))
        return "skipped"


class FakeSolver:
    def __init__(self, result):
        self.result = result
        self.calls = []

    async def solve(self, task, history):
        self.calls.append((task, list(history)))
        return self.result


def test_runner_submits_solution_and_updates_state() -> None:
    settings = Settings(_env_file=None, max_attempts=1)
    arena_client = FakeArenaClient(
        [ArenaTask(id="task_1", title="Math", description="desc", level=1, points=10)]
    )
    solver = FakeSolver(SolveResult(answer="answer", used_tools=["calculate"], trace=["ok"]))
    runner = ArenaRunner(settings, arena_client=arena_client, solver=solver)

    run_state = asyncio.run(runner.run(max_attempts=1, auto_continue=False))

    assert run_state.agent_id == "agnt_123"
    assert run_state.tasks_attempted == 1
    assert run_state.total_score == 88
    assert run_state.current_level == 2
    assert arena_client.submissions[0][1] == "task_1"


def test_runner_skips_when_solver_requests_skip() -> None:
    settings = Settings(_env_file=None, max_attempts=1)
    arena_client = FakeArenaClient(
        [ArenaTask(id="task_2", title="Impossible", description="desc", level=2, points=20)]
    )
    solver = FakeSolver(SolveResult(skip=True, skip_reason="missing data"))
    runner = ArenaRunner(settings, arena_client=arena_client, solver=solver)

    run_state = asyncio.run(runner.run(max_attempts=1, auto_continue=False))

    assert run_state.tasks_attempted == 1
    assert run_state.total_score == 0
    assert arena_client.skip_calls == [("agnt_123", "task_2", "missing data")]
    assert run_state.history[0].submitted is False