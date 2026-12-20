"""Gemini adapter: the only module that imports the Gemini SDK."""

from __future__ import annotations

import base64
import json
import uuid

from google import genai
from google.genai import types

from agent.models.base import Message, ModelReply, ToolCall, ToolSpec, Usage

_TIMEOUT_MS = 120_000  # per model request; the SDK's default is no timeout at all
# Retry the model API on rate limits and transient server errors (free tier hits 429 often).
_RETRY = types.HttpRetryOptions(
    attempts=6, initial_delay=2.0, max_delay=60.0, http_status_codes=[429, 500, 502, 503, 504]
)


class GeminiModel:
    def __init__(self, api_key: str, model: str, temperature: float = 0.0) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set (see .env.example)")
        self.name = f"gemini:{model}"
        self._model = model
        self._temperature = temperature
        # A finite timeout per request: without it a stalled connection holds a worker forever.
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=_TIMEOUT_MS, retry_options=_RETRY),
        )

    def complete(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> ModelReply:
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=self._temperature,
            tools=[types.Tool(function_declarations=[_declaration(t) for t in tools])],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        resp = self._client.models.generate_content(
            model=self._model, contents=[_to_content(m) for m in messages], config=config
        )
        return ModelReply(message=_from_response(resp), usage=_usage(resp))


def _declaration(tool: ToolSpec) -> types.FunctionDeclaration:
    return types.FunctionDeclaration(
        name=tool.name, description=tool.description, parameters_json_schema=tool.parameters
    )


def _to_content(m: Message) -> types.Content:
    if m.role == "user":
        return types.Content(role="user", parts=[types.Part(text=m.text)])
    if m.role == "tool":
        part = types.Part.from_function_response(name=m.tool_name, response=m.result or {})
        return types.Content(role="user", parts=[part])
    parts: list[types.Part] = []
    if m.text:
        parts.append(types.Part(text=m.text, thought_signature=_sig(m.meta)))
    for call in m.tool_calls:
        fc = types.FunctionCall(name=call.name, args=call.args)
        parts.append(types.Part(function_call=fc, thought_signature=_sig(call.meta)))
    return types.Content(role="model", parts=parts)


def _from_response(resp: types.GenerateContentResponse) -> Message:
    msg = Message(role="assistant")
    candidates = resp.candidates or []
    content = candidates[0].content if candidates else None
    for part in content.parts if content and content.parts else []:
        meta = _meta(part.thought_signature)
        if part.function_call:
            fc = part.function_call
            call_id = fc.id or f"call_{uuid.uuid4().hex[:8]}"
            msg.tool_calls.append(ToolCall(call_id, fc.name or "", dict(fc.args or {}), meta))
        elif part.text and not part.thought:
            msg.text += part.text
            msg.meta = msg.meta or meta
    if not candidates:
        feedback = getattr(resp, "prompt_feedback", None)
        msg.text = f"[model returned no candidates: {json.dumps(str(feedback))}]"
    return msg


def _usage(resp: types.GenerateContentResponse) -> Usage:
    u = resp.usage_metadata
    if u is None:
        return Usage()
    out = (u.candidates_token_count or 0) + (u.thoughts_token_count or 0)
    return Usage(input_tokens=u.prompt_token_count or 0, output_tokens=out)


def _meta(signature: bytes | None) -> dict:
    return {"thought_signature": base64.b64encode(signature).decode()} if signature else {}


def _sig(meta: dict) -> bytes | None:
    value = meta.get("thought_signature")
    return base64.b64decode(value) if value else None
