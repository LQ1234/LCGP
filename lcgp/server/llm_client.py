"""Unified LLM streaming client for OpenAI and Anthropic."""

from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass, field
from typing import AsyncIterator

import aiohttp

from .tools import TOOL_SCHEMAS

# Adapt shared schema (uses input_schema like Anthropic/MCP) to OpenAI 'parameters'.
TOOLS = [
    {
        "name": t["name"],
        "description": t["description"],
        "parameters": t["input_schema"],
    }
    for t in TOOL_SCHEMAS
]


@dataclass
class StreamEvent:
    type: str  # text_delta, tool_call_start, tool_call_delta, tool_call_end, done, error
    data: dict = field(default_factory=dict)


REASONING_MAP = {
    "none": None,
    "low": "low",
    "medium": "medium",
    "high": "high",
}


def _stringify_tool_content(content) -> str:
    """Convert a generic tool message content (str or list of blocks) to a
    plain string for providers that only accept string tool outputs."""
    if isinstance(content, str):
        return content
    parts = []
    for c in content:
        if c.get("type") == "text":
            parts.append(c["text"])
        elif c.get("type") == "image_url":
            parts.append("[image attached]")
    return "\n".join(parts)


async def stream_openai(
    messages: list[dict],
    model: str = "gpt-5.4",
    thinking: str = "medium",
    temperature: float = 0.7,
    max_tokens: int = 4096,
) -> AsyncIterator[StreamEvent]:
    """Stream from OpenAI Responses API."""
    api_key = os.environ.get("OPENAI_API_KEY", "")
    print(f"[LLM] stream_openai model={model} thinking={thinking} msgs={len(messages)} key={'set' if api_key else 'MISSING'}")

    # Build tools for Responses API format
    tools_payload = []
    for tool in TOOLS:
        tools_payload.append({
            "type": "function",
            "name": tool["name"],
            "description": tool["description"],
            "parameters": tool["parameters"],
            "strict": False,
        })

    # Build input from messages — convert tool_calls/tool to OpenAI Responses format
    input_msgs = []
    for msg in messages:
        role = msg["role"]
        if role == "tool":
            input_msgs.append({
                "type": "function_call_output",
                "call_id": msg["tool_call_id"],
                "output": _stringify_tool_content(msg.get("content", "")),
            })
            continue

        # For OpenAI Responses, image content uses input_image / input_text types
        content = msg.get("content", "")
        if isinstance(content, list):
            converted = []
            for c in content:
                if c.get("type") == "image_url":
                    url = c.get("image_url", {}).get("url", "")
                    converted.append({"type": "input_image", "image_url": url})
                elif c.get("type") == "text":
                    converted.append({"type": "input_text", "text": c["text"]})
                else:
                    converted.append(c)
            input_msgs.append({"role": role, "content": converted})
        else:
            input_msgs.append({"role": role, "content": content})

        # Emit tool_calls as separate function_call items after the assistant message
        for tc in msg.get("tool_calls", []) or []:
            input_msgs.append({
                "type": "function_call",
                "call_id": tc["id"],
                "name": tc["name"],
                "arguments": tc["arguments"],
            })

    body: dict = {
        "model": model,
        "input": input_msgs,
        "tools": tools_payload,
        "stream": True,
        "max_output_tokens": max_tokens,
    }

    reasoning = REASONING_MAP.get(thinking)
    if reasoning:
        body["reasoning"] = {"effort": reasoning}
    if not reasoning:
        body["temperature"] = temperature

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    current_tool_call_id = None
    current_tool_name = None
    current_tool_args = ""

    print(f"[LLM] OpenAI request body keys: {list(body.keys())}")
    print(f"[LLM] OpenAI tools: {[t['name'] for t in tools_payload]}")
    print(f"[LLM] OpenAI input messages: {len(input_msgs)}")

    async with aiohttp.ClientSession() as session:
        async with session.post(
            "https://api.openai.com/v1/responses",
            headers=headers,
            json=body,
        ) as resp:
            print(f"[LLM] OpenAI response status: {resp.status}")
            if resp.status != 200:
                error_text = await resp.text()
                print(f"[LLM] OpenAI error: {error_text[:500]}")
                yield StreamEvent("error", {"message": f"OpenAI API error {resp.status}: {error_text}"})
                return

            event_count = 0
            async for line in resp.content:
                line = line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data: "):
                    continue
                data_str = line[6:]
                if data_str == "[DONE]":
                    break

                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                event_type = event.get("type", "")
                event_count += 1
                if event_count <= 10:
                    print(f"[LLM] OpenAI event #{event_count}: {event_type}")

                if event_type == "response.output_text.delta":
                    yield StreamEvent("text_delta", {"content": event.get("delta", "")})

                elif event_type == "response.function_call_arguments.delta":
                    delta = event.get("delta", "")
                    current_tool_args += delta
                    yield StreamEvent("tool_call_delta", {"content": delta})

                elif event_type == "response.output_item.added":
                    item = event.get("item", {})
                    if item.get("type") == "function_call":
                        current_tool_call_id = item.get("call_id", item.get("id", ""))
                        current_tool_name = item.get("name", "")
                        current_tool_args = ""
                        yield StreamEvent("tool_call_start", {
                            "id": current_tool_call_id,
                            "name": current_tool_name,
                        })

                elif event_type == "response.output_item.done":
                    item = event.get("item", {})
                    if item.get("type") == "function_call":
                        yield StreamEvent("tool_call_end", {
                            "id": current_tool_call_id or item.get("call_id", ""),
                            "name": current_tool_name or item.get("name", ""),
                            "arguments": current_tool_args or item.get("arguments", ""),
                        })
                        current_tool_call_id = None
                        current_tool_name = None
                        current_tool_args = ""

                elif event_type == "response.completed":
                    response = event.get("response", {})
                    status = response.get("status", "?")
                    incomplete = response.get("incomplete_details")
                    usage = response.get("usage", {})
                    print(f"[LLM] OpenAI completed: status={status} incomplete={incomplete} usage={usage}")
                    if incomplete:
                        print(f"[LLM] WARNING: response incomplete: {incomplete}")
                    yield StreamEvent("done", {})


async def stream_anthropic(
    messages: list[dict],
    model: str = "claude-opus-4-6-20250415",
    thinking: str = "medium",
    temperature: float = 0.7,
    max_tokens: int = 4096,
) -> AsyncIterator[StreamEvent]:
    """Stream from Anthropic Messages API."""
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    print(f"[LLM] stream_anthropic model={model} thinking={thinking} msgs={len(messages)} key={'set' if api_key else 'MISSING'}")

    def _conv_content(content):
        """Convert a generic content list to Anthropic block list."""
        if isinstance(content, str):
            return [{"type": "text", "text": content}] if content else []
        out = []
        for c in content:
            if c.get("type") == "text":
                out.append({"type": "text", "text": c["text"]})
            elif c.get("type") == "image_url":
                url = c.get("image_url", {}).get("url", "")
                if url.startswith("data:"):
                    media_type = url.split(";")[0].split(":")[1]
                    b64data = url.split(",")[1]
                    out.append({
                        "type": "image",
                        "source": {"type": "base64", "media_type": media_type, "data": b64data},
                    })
        return out

    # Extract system, build chat_messages with proper tool_use/tool_result blocks.
    system_content = ""
    chat_messages = []
    for msg in messages:
        role = msg["role"]
        if role == "system":
            if isinstance(msg.get("content"), list):
                system_content = " ".join(
                    c.get("text", "") for c in msg["content"] if c.get("type") == "text"
                )
            else:
                system_content = msg.get("content", "")
            continue

        if role == "tool":
            # Convert generic tool result to Anthropic tool_result block.
            tool_content = _conv_content(msg.get("content", "")) or [
                {"type": "text", "text": ""}
            ]
            # Merge into the previous user message if it's a user, else create one.
            block = {
                "type": "tool_result",
                "tool_use_id": msg["tool_call_id"],
                "content": tool_content,
            }
            if chat_messages and chat_messages[-1]["role"] == "user":
                chat_messages[-1]["content"].append(block)
            else:
                chat_messages.append({"role": "user", "content": [block]})
            continue

        # Regular user/assistant message
        content_blocks = _conv_content(msg.get("content", ""))

        if role == "assistant":
            # Append tool_use blocks for any tool_calls in this assistant turn.
            for tc in msg.get("tool_calls", []) or []:
                try:
                    input_obj = json.loads(tc["arguments"]) if tc.get("arguments") else {}
                except (json.JSONDecodeError, TypeError):
                    input_obj = {"raw": tc.get("arguments", "")}
                content_blocks.append({
                    "type": "tool_use",
                    "id": tc["id"],
                    "name": tc["name"],
                    "input": input_obj,
                })

        if not content_blocks:
            # Anthropic doesn't accept empty content
            continue

        # Merge consecutive same-role messages
        if chat_messages and chat_messages[-1]["role"] == role:
            chat_messages[-1]["content"].extend(content_blocks)
        else:
            chat_messages.append({"role": role, "content": content_blocks})

    # Build tools
    tools_payload = []
    for tool in TOOLS:
        tools_payload.append({
            "name": tool["name"],
            "description": tool["description"],
            "input_schema": tool["parameters"],
        })

    body: dict = {
        "model": model,
        "messages": chat_messages,
        "tools": tools_payload,
        "max_tokens": max_tokens,
        "stream": True,
    }

    if system_content:
        body["system"] = system_content

    # Thinking budget — must be less than max_tokens.
    # When thinking is enabled, max_tokens INCLUDES the thinking tokens.
    # We give the response at least 8192 tokens of headroom on top of the
    # thinking budget so tool args and response text aren't truncated.
    thinking_map = {"low": 2048, "medium": 8192, "high": 32768}
    if thinking in thinking_map:
        budget = thinking_map[thinking]
        response_headroom = 8192
        needed = budget + response_headroom
        if max_tokens < needed:
            max_tokens = needed
            body["max_tokens"] = max_tokens
        body["thinking"] = {
            "type": "enabled",
            "budget_tokens": budget,
        }
    else:
        body["temperature"] = temperature

    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }

    current_tool_id = None
    current_tool_name = None
    current_tool_args = ""

    print(f"[LLM] Anthropic request: model={body['model']} messages={len(chat_messages)} system_len={len(system_content)}")
    print(f"[LLM] Anthropic body keys: {list(body.keys())}")

    async with aiohttp.ClientSession() as session:
        async with session.post(
            "https://api.anthropic.com/v1/messages",
            headers=headers,
            json=body,
        ) as resp:
            print(f"[LLM] Anthropic response status: {resp.status}")
            if resp.status != 200:
                error_text = await resp.text()
                print(f"[LLM] Anthropic error: {error_text[:500]}")
                yield StreamEvent("error", {"message": f"Anthropic API error {resp.status}: {error_text}"})
                return

            event_count = 0
            async for line in resp.content:
                line = line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data: "):
                    continue
                data_str = line[6:]

                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                event_type = event.get("type", "")
                event_count += 1
                if event_count <= 10:
                    print(f"[LLM] Anthropic event #{event_count}: {event_type}")

                if event_type == "content_block_start":
                    block = event.get("content_block", {})
                    if block.get("type") == "tool_use":
                        current_tool_id = block.get("id", "")
                        current_tool_name = block.get("name", "")
                        current_tool_args = ""
                        yield StreamEvent("tool_call_start", {
                            "id": current_tool_id,
                            "name": current_tool_name,
                        })

                elif event_type == "content_block_delta":
                    delta = event.get("delta", {})
                    if delta.get("type") == "text_delta":
                        yield StreamEvent("text_delta", {"content": delta.get("text", "")})
                    elif delta.get("type") == "input_json_delta":
                        partial = delta.get("partial_json", "")
                        current_tool_args += partial
                        yield StreamEvent("tool_call_delta", {"content": partial})

                elif event_type == "content_block_stop":
                    if current_tool_id:
                        yield StreamEvent("tool_call_end", {
                            "id": current_tool_id,
                            "name": current_tool_name or "",
                            "arguments": current_tool_args,
                        })
                        current_tool_id = None
                        current_tool_name = None
                        current_tool_args = ""

                elif event_type == "message_delta":
                    # Anthropic emits stop_reason here (end_turn, max_tokens, tool_use, ...)
                    delta = event.get("delta", {})
                    stop_reason = delta.get("stop_reason")
                    if stop_reason:
                        usage = event.get("usage", {})
                        print(f"[LLM] Anthropic stop_reason={stop_reason} usage={usage}")
                        if stop_reason == "max_tokens":
                            print(f"[LLM] WARNING: response truncated by max_tokens!")
                            yield StreamEvent("text_delta", {
                                "content": "\n\n*[Response truncated by max_tokens — increase the limit in Settings]*"
                            })
                        elif stop_reason == "end_turn":
                            print(f"[LLM] end_turn with no further tool calls.")

                elif event_type == "message_stop":
                    yield StreamEvent("done", {})


MODEL_MAP = {
    "gpt-5.4": ("openai", "gpt-5.4"),
    "claude-4.6": ("anthropic", "claude-opus-4-6"),
    "claude-sonnet-4.6": ("anthropic", "claude-sonnet-4-6"),
}


async def stream_chat(
    messages: list[dict],
    model: str = "gpt-5.4",
    thinking: str = "medium",
    temperature: float = 0.7,
    max_tokens: int = 4096,
) -> AsyncIterator[StreamEvent]:
    """Route to the appropriate provider."""
    provider, model_id = MODEL_MAP.get(model, ("openai", model))
    print(f"[LLM] stream_chat model={model!r} -> provider={provider} model_id={model_id}")

    if provider == "openai":
        async for event in stream_openai(messages, model_id, thinking, temperature, max_tokens):
            yield event
    else:
        async for event in stream_anthropic(messages, model_id, thinking, temperature, max_tokens):
            yield event
