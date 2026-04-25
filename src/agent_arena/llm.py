from __future__ import annotations

from typing import Any, Protocol

import httpx
from openai import AsyncOpenAI

from .config import Settings
from .models import ChatResponse, ToolCall


class ChatClient(Protocol):
    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> ChatResponse:
        ...


class LiteLLMChatClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._client = AsyncOpenAI(
            api_key=settings.litellm_api_key,
            base_url=settings.litellm_api_base,
            timeout=settings.request_timeout_seconds,
            http_client=httpx.AsyncClient(headers={"User-Agent": settings.user_agent}),
        )

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> ChatResponse:
        payload: dict[str, Any] = {
            "model": self.settings.model_name,
            "messages": messages,
            "temperature": self.settings.temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        response = await self._client.chat.completions.create(**payload)
        message = response.choices[0].message
        tool_calls = []
        for item in message.tool_calls or []:
            tool_calls.append(
                ToolCall(
                    id=item.id,
                    name=item.function.name,
                    arguments=item.function.arguments or "{}",
                )
            )
        return ChatResponse(content=self._flatten_content(message.content), tool_calls=tool_calls)

    async def list_models(self) -> list[str]:
        response = await self._client.models.list()
        return [model.id for model in response.data]

    def _flatten_content(self, content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and item.get("text"):
                    parts.append(str(item["text"]))
                else:
                    text = getattr(item, "text", None)
                    if isinstance(text, str):
                        parts.append(text)
            return "\n".join(parts)
        return ""
