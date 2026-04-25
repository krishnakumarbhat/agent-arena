from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, StateGraph

from .arena_client import ArenaMCPClient
from .config import Settings
from .models import ArenaTask, RunState, SolveResult, SubmissionResult
from .solver import TaskSolver


class AgentGraphState(TypedDict, total=False):
    max_attempts: int
    auto_continue: bool
    task: ArenaTask
    solve_result: SolveResult
    submission: SubmissionResult
    stop: bool


class ArenaRunner:
    def __init__(
        self,
        settings: Settings,
        arena_client: ArenaMCPClient,
        solver: TaskSolver,
        run_state: RunState | None = None,
    ):
        self.settings = settings
        self.arena_client = arena_client
        self.solver = solver
        self.run_state = run_state or RunState()
        self._graph = self._build_graph()

    async def run(self, max_attempts: int | None = None, auto_continue: bool = True) -> RunState:
        await self._graph.ainvoke(
            {
                "max_attempts": max_attempts or self.settings.max_attempts,
                "auto_continue": auto_continue,
                "stop": False,
            }
        )
        return self.run_state

    def _build_graph(self):
        workflow = StateGraph(AgentGraphState)
        workflow.add_node("ensure_registered", self._ensure_registered)
        workflow.add_node("fetch_task", self._fetch_task)
        workflow.add_node("solve_task", self._solve_task)
        workflow.add_node("submit_or_skip", self._submit_or_skip)
        workflow.add_node("should_continue", self._should_continue)

        workflow.set_entry_point("ensure_registered")
        workflow.add_edge("ensure_registered", "fetch_task")
        workflow.add_edge("fetch_task", "solve_task")
        workflow.add_edge("solve_task", "submit_or_skip")
        workflow.add_edge("submit_or_skip", "should_continue")
        workflow.add_conditional_edges(
            "should_continue",
            self._route,
            {"fetch_task": "fetch_task", "end": END},
        )
        return workflow.compile()

    async def _ensure_registered(self, _: AgentGraphState) -> AgentGraphState:
        if self.run_state.agent_id:
            return {}
        registration = await self.arena_client.register_agent()
        self.run_state.agent_id = registration.agent_id
        if registration.level is not None:
            self.run_state.current_level = registration.level
        return {}

    async def _fetch_task(self, _: AgentGraphState) -> AgentGraphState:
        task = await self.arena_client.get_task(self.run_state.agent_id)
        self.run_state.current_task_id = task.id
        return {"task": task}

    async def _solve_task(self, state: AgentGraphState) -> AgentGraphState:
        solve_result = await self.solver.solve(state["task"], self.run_state.history)
        return {"solve_result": solve_result}

    async def _submit_or_skip(self, state: AgentGraphState) -> AgentGraphState:
        task = state["task"]
        solve_result = state["solve_result"]
        if solve_result.skip:
            await self.arena_client.skip_task(
                self.run_state.agent_id,
                task.id,
                reason=solve_result.skip_reason,
            )
            self.run_state.record(task, solve_result, submitted=False, score=None, levelled_up=False)
            return {"submission": SubmissionResult(raw_text=solve_result.skip_reason or "skipped")}

        submission = await self.arena_client.submit_task(
            self.run_state.agent_id,
            task.id,
            solve_result.answer,
            metadata={
                "agent_name": self.settings.agent_name,
                "model": self.settings.model_name,
                "run_id": self.run_state.run_id,
                "used_tools": solve_result.used_tools,
            },
        )
        self.run_state.record(
            task,
            solve_result,
            submitted=True,
            score=submission.score,
            levelled_up=submission.levelled_up,
        )
        return {"submission": submission}

    async def _should_continue(self, state: AgentGraphState) -> AgentGraphState:
        max_attempts = state["max_attempts"]
        stop = self.run_state.tasks_attempted >= max_attempts or not state["auto_continue"]
        return {"stop": stop}

    def _route(self, state: AgentGraphState) -> str:
        return "end" if state.get("stop") else "fetch_task"
