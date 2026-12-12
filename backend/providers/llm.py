"""Unified async LLM provider supporting local Ollama (default) and optional Gemini API."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

import httpx

from backend.config import Settings, settings


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    thought_signature: bytes | None = None


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    ttft_ms: float = 0.0
    total_ms: float = 0.0


class BaseLLMProvider:
    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        on_token: Callable[[str], Awaitable[None]] | None = None,
        temperature: float = 0.3,
    ) -> LLMResponse:
        raise NotImplementedError


class OllamaLLMProvider(BaseLLMProvider):
    """Streaming async client for local Ollama (/api/chat) with tool-calling & TTFT tracking."""

    def __init__(self, base_url: str, model: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0))

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        on_token: Callable[[str], Awaitable[None]] | None = None,
        temperature: float = 0.3,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": temperature,
                "num_predict": 120,
                "repeat_penalty": 1.15,
                "num_ctx": 2048,
            },
        }
        if tools:
            payload["tools"] = tools

        t0 = time.perf_counter()
        ttft_ms: float | None = None
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        async with self._client.stream("POST", f"{self.base_url}/api/chat", json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                msg = chunk.get("message") or {}

                content = msg.get("content") or ""
                if content:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    text_parts.append(content)
                    if on_token:
                        await on_token(content)

                raw_tcs = msg.get("tool_calls") or []
                if raw_tcs:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    for idx, tc in enumerate(raw_tcs):
                        fn = tc.get("function") or {}
                        args = fn.get("arguments") or {}
                        if isinstance(args, str):
                            try:
                                args = json.loads(args)
                            except json.JSONDecodeError:
                                args = {}
                        tool_calls.append(
                            ToolCall(
                                id=tc.get("id") or f"call_{idx}_{int(time.time() * 1000)}",
                                name=fn.get("name", ""),
                                arguments=args,
                            )
                        )

        total_ms = (time.perf_counter() - t0) * 1000.0
        return LLMResponse(
            text="".join(text_parts).strip(),
            tool_calls=tool_calls,
            ttft_ms=round(ttft_ms if ttft_ms is not None else total_ms, 1),
            total_ms=round(total_ms, 1),
        )


class GeminiLLMProvider(BaseLLMProvider):
    """Optional Google GenAI SDK adapter (enabled when LLM_PROVIDER=gemini and GEMINI_API_KEY is set)."""

    def __init__(self, api_key: str, model: str) -> None:
        from google import genai

        self.client = genai.Client(api_key=api_key)
        self.model = model

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        on_token: Callable[[str], Awaitable[None]] | None = None,
        temperature: float = 0.3,
    ) -> LLMResponse:
        from google.genai import types

        system_instruction = ""
        contents: list[types.Content] = []
        for m in messages:
            role = m["role"]
            if role == "system":
                system_instruction = m["content"]
            elif role == "user":
                contents.append(types.Content(role="user", parts=[types.Part.from_text(text=m["content"])]))
            elif role == "assistant":
                parts: list[types.Part] = []
                if m.get("content"):
                    parts.append(types.Part.from_text(text=m["content"]))
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    sig = tc.get("thought_signature")
                    if isinstance(sig, str):
                        import base64 as _b64

                        sig = _b64.b64decode(sig)
                    fc_part = types.Part(
                        function_call=types.FunctionCall(
                            name=fn.get("name", ""),
                            args=fn.get("arguments") or {},
                        ),
                        thought_signature=sig,
                    )
                    parts.append(fc_part)
                if parts:
                    contents.append(types.Content(role="model", parts=parts))
            elif role == "tool":
                try:
                    parsed = json.loads(m["content"]) if isinstance(m["content"], str) else m["content"]
                except json.JSONDecodeError:
                    parsed = {"result": m["content"]}
                contents.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_function_response(
                                name=m.get("name", "tool"),
                                response=parsed if isinstance(parsed, dict) else {"result": parsed},
                            )
                        ],
                    )
                )

        gemini_tools = None
        if tools:
            decls = []
            for t in tools:
                fn = t["function"]
                decls.append(
                    types.FunctionDeclaration(
                        name=fn["name"],
                        description=fn["description"],
                        parameters_json_schema=fn["parameters"],
                    )
                )
            gemini_tools = [types.Tool(function_declarations=decls)]

        cfg = types.GenerateContentConfig(
            system_instruction=system_instruction or None,
            temperature=temperature,
            max_output_tokens=220,
            tools=gemini_tools,
            thinking_config=types.ThinkingConfig(thinking_level="MINIMAL"),
        )

        t0 = time.perf_counter()
        response = None
        for attempt in range(5):
            try:
                t0 = time.perf_counter()
                response = await self.client.aio.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=cfg,
                )
                break
            except Exception as exc:
                msg = str(exc)
                if ("429" in msg or "RESOURCE_EXHAUSTED" in msg) and attempt < 4:
                    import asyncio as _asyncio
                    import re as _re

                    m = _re.search(r"retry in (\d+(?:\.\d+)?)s", msg, flags=_re.IGNORECASE)
                    wait_s = min(65.0, float(m.group(1)) + 2.0) if m else (15.0 * (attempt + 1))
                    await _asyncio.sleep(wait_s)
                    continue
                raise
        assert response is not None
        total_ms = (time.perf_counter() - t0) * 1000.0

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        if response.candidates:
            for part in response.candidates[0].content.parts or []:
                if getattr(part, "text", None):
                    text_parts.append(part.text)
                if getattr(part, "function_call", None):
                    fc = part.function_call
                    tool_calls.append(
                        ToolCall(
                            id=f"gemini_{fc.name}_{int(time.time() * 1000)}",
                            name=fc.name,
                            arguments=dict(fc.args or {}),
                            thought_signature=getattr(part, "thought_signature", None),
                        )
                    )

        full_text = "".join(text_parts).strip()
        if full_text and on_token:
            await on_token(full_text)

        return LLMResponse(
            text=full_text,
            tool_calls=tool_calls,
            ttft_ms=round(total_ms, 1),
            total_ms=round(total_ms, 1),
        )


def create_llm_provider(cfg: Settings | None = None) -> BaseLLMProvider:
    c = cfg or settings
    if c.llm_provider.lower() == "gemini" and c.gemini_api_key.strip():
        return GeminiLLMProvider(api_key=c.gemini_api_key.strip(), model=c.gemini_model)
    return OllamaLLMProvider(base_url=c.ollama_base_url, model=c.ollama_model)
