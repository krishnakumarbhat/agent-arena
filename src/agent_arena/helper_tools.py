from __future__ import annotations

import asyncio
import ast
import json
import math
import operator
import sys
from typing import Any, Callable

import httpx

from .config import Settings

ALLOWED_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
ALLOWED_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
ALLOWED_FUNCTIONS = {
    "abs": abs,
    "ceil": math.ceil,
    "floor": math.floor,
    "max": max,
    "min": min,
    "round": round,
    "sqrt": math.sqrt,
    "sum": sum,
}
ALLOWED_NAMES = {"e": math.e, "pi": math.pi}


class HelperToolbox:
    def __init__(self, settings: Settings, http_client_factory: Callable[[], Any] | None = None):
        self.settings = settings
        self._http_client_factory = http_client_factory or self._default_http_client

    @property
    def openai_tool_schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "web_search",
                    "description": "Search the web for up-to-date facts before answering factual tasks.",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "calculate",
                    "description": "Evaluate a numeric expression exactly.",
                    "parameters": {
                        "type": "object",
                        "properties": {"expression": {"type": "string"}},
                        "required": ["expression"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "run_python",
                    "description": "Run short Python snippets to validate algorithms or generate exact outputs.",
                    "parameters": {
                        "type": "object",
                        "properties": {"code": {"type": "string"}},
                        "required": ["code"],
                        "additionalProperties": False,
                    },
                },
            },
        ]

    async def execute_tool(self, name: str, arguments_json: str) -> str:
        try:
            arguments = json.loads(arguments_json) if arguments_json else {}
        except json.JSONDecodeError as exc:
            return f"Invalid tool arguments: {exc}"

        if name == "web_search":
            return await self.web_search(str(arguments.get("query", "")))
        if name == "calculate":
            return self.calculate(str(arguments.get("expression", "")))
        if name == "run_python":
            return await self.run_python(str(arguments.get("code", "")))
        return f"Unknown tool: {name}"

    async def web_search(self, query: str) -> str:
        if not query.strip():
            return "web_search requires a non-empty query"

        params = {
            "q": query,
            "format": "json",
            "no_html": "1",
            "no_redirect": "1",
        }
        async with self._http_client_factory() as client:
            response = await client.get("https://api.duckduckgo.com/", params=params)
            response.raise_for_status()
            payload = response.json()

        lines: list[str] = []
        heading = payload.get("Heading")
        abstract = payload.get("AbstractText")
        answer = payload.get("Answer")
        if heading:
            lines.append(f"Heading: {heading}")
        if answer:
            lines.append(f"Answer: {answer}")
        if abstract:
            lines.append(f"Abstract: {abstract}")

        related = payload.get("RelatedTopics") or []
        flattened: list[str] = []
        for item in related:
            if isinstance(item, dict) and item.get("Text"):
                flattened.append(str(item["Text"]))
            elif isinstance(item, dict) and isinstance(item.get("Topics"), list):
                for sub_item in item["Topics"]:
                    if isinstance(sub_item, dict) and sub_item.get("Text"):
                        flattened.append(str(sub_item["Text"]))
            if len(flattened) >= 5:
                break
        if flattened:
            lines.append("Related:")
            lines.extend(f"- {item}" for item in flattened[:5])

        if not lines:
            return "No search summary returned."
        return self._truncate("\n".join(lines))

    def calculate(self, expression: str) -> str:
        if not expression.strip():
            return "calculate requires a non-empty expression"
        try:
            node = ast.parse(expression, mode="eval")
            result = self._eval_ast(node.body)
        except Exception as exc:
            return f"Calculation error: {exc}"
        return f"Result: {result}"

    async def run_python(self, code: str) -> str:
        if not code.strip():
            return "run_python requires non-empty code"

        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            "-c",
            code,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(),
                timeout=self.settings.python_timeout_seconds,
            )
        except asyncio.TimeoutError:
            process.kill()
            await process.communicate()
            return f"Python timed out after {self.settings.python_timeout_seconds} seconds"

        stdout_text = stdout.decode().strip()
        stderr_text = stderr.decode().strip()
        parts = [f"exit_code={process.returncode}"]
        if stdout_text:
            parts.append(f"stdout:\n{stdout_text}")
        if stderr_text:
            parts.append(f"stderr:\n{stderr_text}")
        return self._truncate("\n".join(parts))

    def _default_http_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            timeout=self.settings.web_search_timeout_seconds,
            headers={"User-Agent": self.settings.user_agent},
        )

    def _eval_ast(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value
            raise ValueError("Only numeric constants are allowed")
        if isinstance(node, ast.BinOp) and type(node.op) in ALLOWED_BINARY_OPERATORS:
            left = self._eval_ast(node.left)
            right = self._eval_ast(node.right)
            return ALLOWED_BINARY_OPERATORS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in ALLOWED_UNARY_OPERATORS:
            operand = self._eval_ast(node.operand)
            return ALLOWED_UNARY_OPERATORS[type(node.op)](operand)
        if isinstance(node, ast.Name) and node.id in ALLOWED_NAMES:
            return ALLOWED_NAMES[node.id]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ALLOWED_FUNCTIONS:
            function = ALLOWED_FUNCTIONS[node.func.id]
            args = [self._eval_ast(arg) for arg in node.args]
            return function(*args)
        if isinstance(node, ast.List):
            return [self._eval_ast(element) for element in node.elts]
        raise ValueError(f"Unsupported expression: {ast.dump(node, include_attributes=False)}")

    def _truncate(self, text: str) -> str:
        if len(text) <= self.settings.max_tool_output_chars:
            return text
        return text[: self.settings.max_tool_output_chars] + "\n...[truncated]"
