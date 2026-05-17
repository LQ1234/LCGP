"""Chat router: conversation CRUD, LLM streaming with tool execution."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import traceback
from datetime import datetime

import yaml
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from .models import (
    ChatMessage, Conversation, ConversationSummary,
    ForkRequest, SendMessageRequest, ToolCall, UpdateConversationRequest, new_id,
)
from . import interpreter as interp
from .llm_client import stream_chat, StreamEvent
from .system_prompt import build_system_prompt, SETUP_IMAGE_PATH
from .settings import load_settings
from .camera import get_manager

router = APIRouter(prefix="/api/chats", tags=["chat"])

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data")
CHATS_DIR = os.path.join(DATA_DIR, "chats")


def _chat_path(chat_id: str) -> str:
    return os.path.join(CHATS_DIR, f"{chat_id}.yaml")


def _load_conversation(chat_id: str) -> Conversation:
    path = _chat_path(chat_id)
    if not os.path.exists(path):
        raise HTTPException(404, "Conversation not found")
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    return Conversation(**data)


def _save_conversation(conv: Conversation):
    os.makedirs(CHATS_DIR, exist_ok=True)
    with open(_chat_path(conv.id), "w") as f:
        yaml.dump(conv.model_dump(), f, default_flow_style=False, allow_unicode=True)


def _workspace_path(chat_id: str) -> str:
    return os.path.join(DATA_DIR, "workspaces", chat_id)


def _image_to_base64(path: str) -> str | None:
    """Read an image file and return as base64 data URI."""
    if not os.path.isfile(path):
        return None
    ext = os.path.splitext(path)[1].lower()
    mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".gif": "image/gif", ".webp": "image/webp"}.get(ext, "image/png")
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    return f"data:{mime};base64,{data}"


def _build_llm_messages(conv: Conversation, workspace: str) -> list[dict]:
    """Convert conversation to LLM message format."""
    system_prompt = build_system_prompt(workspace)

    msgs = [{"role": "system", "content": system_prompt}]

    setup_image_included = False

    for msg in conv.messages:
        if msg.role == "user":
            content_parts = []

            if not setup_image_included and os.path.isfile(SETUP_IMAGE_PATH):
                b64 = _image_to_base64(SETUP_IMAGE_PATH)
                if b64:
                    content_parts.append({
                        "type": "image_url",
                        "image_url": {"url": b64},
                    })
                    setup_image_included = True

            for img_path in msg.images:
                abs_path = img_path if os.path.isabs(img_path) else os.path.join(workspace, img_path)
                b64 = _image_to_base64(abs_path)
                if b64:
                    content_parts.append({
                        "type": "image_url",
                        "image_url": {"url": b64},
                    })

            content_parts.append({"type": "text", "text": msg.content})
            msgs.append({"role": "user", "content": content_parts})

        elif msg.role == "assistant":
            # Build tool_calls list from saved tool_calls.
            # The saved `input` field is the extracted code/path/etc, but the
            # API expects JSON arguments — re-wrap into the expected JSON form.
            tool_calls = []
            for tc in msg.tool_calls:
                if not tc.name:
                    continue
                # Reconstruct arguments JSON. Most tools take "code", "path",
                # or {} (take_picture); we don't know the exact arg name from
                # just `input`, so do best-effort.
                arg_field = "code"
                if tc.name == "read_file" or tc.name == "write_file":
                    arg_field = "path"
                if tc.name in ("take_picture", "take_wrist_picture"):
                    args_obj = {}
                else:
                    args_obj = {arg_field: tc.input}
                tool_calls.append({
                    "id": tc.id or f"saved_{len(tool_calls)}",
                    "name": tc.name,
                    "arguments": json.dumps(args_obj),
                })

            assistant_entry: dict = {"role": "assistant", "content": msg.content}
            if tool_calls:
                assistant_entry["tool_calls"] = tool_calls
            msgs.append(assistant_entry)

            # Add tool results as separate "tool" role messages.
            # Only include images for tools that explicitly produce images
            # (take_picture, take_wrist_picture, read_file). The interpreter
            # tools may have UI image links in tc.images but those are debug
            # paths, not LLM-visible content.
            IMAGE_PRODUCING_TOOLS = {"take_picture", "take_wrist_picture", "read_file"}
            for tc in msg.tool_calls:
                if not tc.name:
                    continue
                result_blocks: list[dict] = [{
                    "type": "text",
                    "text": tc.output or "(no output)",
                }]
                if tc.name in IMAGE_PRODUCING_TOOLS:
                    for img_path in tc.images or []:
                        b64 = _image_to_base64(img_path)
                        if b64:
                            result_blocks.append({
                                "type": "image_url",
                                "image_url": {"url": b64},
                            })
                msgs.append({
                    "role": "tool",
                    "tool_call_id": tc.id or f"saved_{tc.name}",
                    "content": result_blocks,
                })

    return msgs


# ── Active generation state ──────────────────────────────────────
# Each active generation stores its SSE events in a buffer so that
# reconnecting clients can replay them, and the generation continues
# independently of any HTTP connection.

class GenerationState:
    def __init__(self):
        self.events: list[str] = []  # SSE-formatted strings
        self.done = False
        self.abort = asyncio.Event()
        self.new_event = asyncio.Event()  # signaled when new events are appended
        self.task: asyncio.Task | None = None

    def append(self, sse: str):
        self.events.append(sse)
        self.new_event.set()
        self.new_event = asyncio.Event()  # reset for next waiter

    def finish(self):
        self.done = True
        self.new_event.set()


_active: dict[str, GenerationState] = {}


# ── CRUD ──────────────────────────────────────────────────────────

@router.get("")
async def list_conversations():
    os.makedirs(CHATS_DIR, exist_ok=True)
    convs = []
    for fname in os.listdir(CHATS_DIR):
        if not fname.endswith(".yaml"):
            continue
        with open(os.path.join(CHATS_DIR, fname)) as f:
            data = yaml.safe_load(f) or {}
        convs.append(ConversationSummary(
            id=data.get("id", fname[:-5]),
            title=data.get("title", "Untitled"),
            created_at=data.get("created_at", ""),
            forked_from=data.get("forked_from"),
            message_count=len(data.get("messages", [])),
        ))
    convs.sort(key=lambda c: c.created_at, reverse=True)
    return convs


@router.post("")
async def create_conversation():
    conv = Conversation()
    _save_conversation(conv)
    return conv


@router.get("/{chat_id}")
async def get_conversation(chat_id: str):
    return _load_conversation(chat_id)


@router.put("/{chat_id}")
async def update_conversation(chat_id: str, body: UpdateConversationRequest):
    conv = _load_conversation(chat_id)
    if body.title is not None:
        conv.title = body.title
    _save_conversation(conv)
    return conv


@router.delete("/{chat_id}")
async def delete_conversation(chat_id: str):
    path = _chat_path(chat_id)
    if os.path.exists(path):
        os.remove(path)
    if chat_id in _active:
        _active[chat_id].abort.set()
    await interp.destroy(chat_id)
    return {"ok": True}


@router.post("/{chat_id}/fork")
async def fork_conversation(chat_id: str, body: ForkRequest):
    conv = _load_conversation(chat_id)
    new_conv = Conversation(
        title=f"{conv.title} (fork)",
        forked_from=chat_id,
        messages=conv.messages[: body.at_index],
    )
    _save_conversation(new_conv)
    return new_conv


# ── Background generation task ────────────────────────────────────

async def _run_generation(chat_id: str, conv: Conversation, workspace: str, gen: GenerationState):
    """Run the full LLM generation loop, appending SSE events to gen."""
    try:
        settings = load_settings()
        print(f"[CHAT] settings: model={settings.model} thinking={settings.thinking} temp={settings.temperature}")
        llm_messages = _build_llm_messages(conv, workspace)
        print(f"[CHAT] built {len(llm_messages)} LLM messages")
        for i, m in enumerate(llm_messages):
            role = m.get("role", "?")
            content = m.get("content", "")
            if isinstance(content, list):
                types = [c.get("type", "?") for c in content]
                print(f"[CHAT]   msg[{i}] role={role} parts={types}")
            else:
                print(f"[CHAT]   msg[{i}] role={role} len={len(content)}")

        assistant_msg = ChatMessage(role="assistant", content="")
        event_count = 0

        async def process_stream(messages: list[dict]):
            nonlocal event_count
            current_tool_call: ToolCall | None = None
            tool_args_buffer = ""

            async for event in stream_chat(
                messages=messages,
                model=settings.model,
                thinking=settings.thinking,
                temperature=settings.temperature,
                max_tokens=settings.max_tokens,
            ):
                if gen.abort.is_set():
                    gen.append(f"event: abort\ndata: {{}}\n\n")
                    return False

                event_count += 1
                if event_count <= 5 or event.type not in ("text_delta", "tool_call_delta"):
                    print(f"[CHAT] event #{event_count}: type={event.type} data={str(event.data)[:200]}")

                if event.type == "text_delta":
                    content = event.data.get("content", "")
                    assistant_msg.content += content
                    gen.append(f"event: text\ndata: {json.dumps({'content': content})}\n\n")

                elif event.type == "tool_call_start":
                    tc_id = event.data.get("id", "")
                    tc_name = event.data.get("name", "")
                    current_tool_call = ToolCall(id=tc_id, name=tc_name)
                    tool_args_buffer = ""
                    gen.append(f"event: tool_call_start\ndata: {json.dumps({'id': tc_id, 'name': tc_name})}\n\n")

                elif event.type == "tool_call_delta":
                    delta = event.data.get("content", "")
                    tool_args_buffer += delta
                    gen.append(f"event: tool_call_delta\ndata: {json.dumps({'content': delta})}\n\n")

                elif event.type == "tool_call_end":
                    args_str = event.data.get("arguments", tool_args_buffer)
                    if current_tool_call:
                        try:
                            args = json.loads(args_str)
                        except json.JSONDecodeError:
                            args = {"code": args_str} if current_tool_call.name == "python_interpreter" else {}

                        current_tool_call.input = args.get("code", args.get("content", args.get("path", args_str)))
                        gen.append(f"event: tool_call\ndata: {json.dumps({'id': current_tool_call.id, 'name': current_tool_call.name, 'input': current_tool_call.input})}\n\n")

                        # Execute tool — stream output lines as they come
                        print(f"[CHAT] executing tool: {current_tool_call.name}")
                        result = await _execute_tool(
                            chat_id, current_tool_call.name, args, workspace, gen
                        )

                        current_tool_call.output = result.get("output", "")
                        current_tool_call.images = result.get("images", [])
                        # llm_images = subset of images sent inline to the LLM.
                        # Only explicit tool outputs (take_picture, read_file)
                        # should send images; debug paths from the python
                        # interpreter are UI-only.
                        llm_images = result.get("llm_images", [])
                        assistant_msg.tool_calls.append(current_tool_call)

                        gen.append(f"event: tool_result\ndata: {json.dumps({'id': current_tool_call.id, 'output': current_tool_call.output, 'images': current_tool_call.images})}\n\n")

                        # Feed result back for continuation using the proper
                        # structured tool format (tool_use / tool_result).
                        # Append the assistant turn that includes the tool_use.
                        messages.append({
                            "role": "assistant",
                            "content": assistant_msg.content,
                            "tool_calls": [{
                                "id": current_tool_call.id,
                                "name": current_tool_call.name,
                                "arguments": args_str if args_str else json.dumps(args),
                            }],
                        })

                        # Build tool result content blocks (text + any inline images).
                        # Use llm_images, NOT images, so debug paths from the
                        # interpreter aren't sent to the LLM.
                        result_blocks: list[dict] = [{
                            "type": "text",
                            "text": current_tool_call.output or "(no output)",
                        }]
                        for img_path in llm_images:
                            b64 = _image_to_base64(img_path)
                            if b64:
                                result_blocks.append({
                                    "type": "image_url",
                                    "image_url": {"url": b64},
                                })

                        messages.append({
                            "role": "tool",
                            "tool_call_id": current_tool_call.id,
                            "content": result_blocks,
                        })

                        current_tool_call = None
                        tool_args_buffer = ""
                        assistant_msg.content = ""

                        # Continue with next LLM call
                        return True  # signal: call again

                elif event.type == "done":
                    pass
                elif event.type == "error":
                    gen.append(f"event: error\ndata: {json.dumps(event.data)}\n\n")

            return False  # no more tool calls, done

        # Loop: call LLM, if it makes a tool call, execute and call again
        print(f"[CHAT] starting LLM stream...")
        needs_continuation = True
        iter_count = 0
        while needs_continuation:
            iter_count += 1
            print(f"[CHAT] === iteration {iter_count} starting (msgs={len(llm_messages)}) ===")
            text_at_start = len(assistant_msg.content)
            tool_calls_at_start = len(assistant_msg.tool_calls)
            needs_continuation = await process_stream(llm_messages)
            text_added = len(assistant_msg.content) - text_at_start
            tools_added = len(assistant_msg.tool_calls) - tool_calls_at_start
            print(f"[CHAT] === iteration {iter_count} done: text+={text_added} tools+={tools_added} continue={needs_continuation} ===")
            if not needs_continuation and text_added == 0 and tools_added == 0:
                print(f"[CHAT] WARNING: iteration produced no output. Model may have stopped early.")

        print(f"[CHAT] stream complete. {event_count} events. assistant content len={len(assistant_msg.content)} tool_calls={len(assistant_msg.tool_calls)}")

        gen.append(f"event: done\ndata: {{}}\n\n")

    except asyncio.CancelledError:
        print(f"[CHAT] Generation cancelled for {chat_id}")
    except Exception as e:
        print(f"[CHAT] ERROR in generation: {e}")
        traceback.print_exc()
        gen.append(f"event: error\ndata: {json.dumps({'message': str(e)})}\n\n")

    finally:
        # Always save whatever we have (partial or complete)
        if assistant_msg.content or assistant_msg.tool_calls:
            if gen.abort.is_set():
                assistant_msg.content += "\n\n*[Generation aborted]*"
            conv.messages.append(assistant_msg)
            _save_conversation(conv)
            print(f"[CHAT] Saved assistant message ({len(assistant_msg.content)} chars, {len(assistant_msg.tool_calls)} tool calls)")

        gen.finish()
        await asyncio.sleep(5)
        _active.pop(chat_id, None)


# ── Message sending + streaming ──────────────────────────────────

@router.post("/{chat_id}/messages")
async def send_message(chat_id: str, body: SendMessageRequest):
    print(f"\n{'='*60}")
    print(f"[CHAT] send_message chat_id={chat_id}")
    print(f"[CHAT] user content: {body.content[:200]!r}")
    conv = _load_conversation(chat_id)
    workspace = _workspace_path(chat_id)
    os.makedirs(workspace, exist_ok=True)

    # Check if interpreter needs restart notice
    interpreter_notice = ""
    if not interp.has_session(chat_id):
        if len(conv.messages) > 0:
            interpreter_notice = "\n\n[System: The Python interpreter has been restarted. All previous variables and state have been lost. You will need to re-import libraries and re-establish connections.]"

    # Capture camera image
    camera_images = []
    try:
        mgr = get_manager()
        capture = mgr.capture_full_res(workspace)
        if "image_path" in capture:
            camera_images.append(capture["image_path"])
            print(f"[CHAT] captured camera image: {capture['image_path']}")
    except Exception as e:
        print(f"[CHAT] camera capture failed: {e}")

    # Build user message
    user_content = body.content + interpreter_notice
    user_msg = ChatMessage(
        role="user",
        content=user_content,
        images=camera_images,
    )
    conv.messages.append(user_msg)
    _save_conversation(conv)

    # Auto-title on first message
    if len(conv.messages) == 1:
        conv.title = body.content[:60] + ("..." if len(body.content) > 60 else "")
        _save_conversation(conv)

    # Start background generation
    gen = GenerationState()
    _active[chat_id] = gen
    gen.task = asyncio.create_task(_run_generation(chat_id, conv, workspace, gen))

    # Stream events to client
    return _make_stream_response(chat_id, gen, start_from=0)


@router.get("/{chat_id}/stream")
async def reconnect_stream(chat_id: str, from_event: int = 0):
    """Reconnect to an active generation stream, replaying missed events."""
    gen = _active.get(chat_id)
    if gen is None:
        return StreamingResponse(
            _empty_done_stream(),
            media_type="text/event-stream",
        )
    return _make_stream_response(chat_id, gen, start_from=from_event)


def _make_stream_response(chat_id: str, gen: GenerationState, start_from: int):
    async def stream():
        cursor = start_from
        while True:
            # Emit any buffered events we haven't sent yet
            while cursor < len(gen.events):
                yield gen.events[cursor]
                cursor += 1

            if gen.done:
                break

            # Wait for new events
            try:
                await asyncio.wait_for(gen.new_event.wait(), timeout=30.0)
            except asyncio.TimeoutError:
                # Send keepalive
                yield f": keepalive\n\n"

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


async def _empty_done_stream():
    yield f"event: done\ndata: {{}}\n\n"


@router.post("/{chat_id}/abort")
async def abort_stream(chat_id: str):
    print(f"[CHAT] ABORT requested for {chat_id}")
    gen = _active.get(chat_id)
    if gen:
        gen.abort.set()
        # Also cancel any running interpreter
        session = interp.get_session(chat_id)
        if session:
            session.cancel()
        # Cancel the background task
        if gen.task and not gen.task.done():
            gen.task.cancel()
        gen.finish()
    return {"ok": True}


@router.get("/{chat_id}/generating")
async def is_generating(chat_id: str):
    """Check if a generation is currently active for this chat."""
    gen = _active.get(chat_id)
    return {
        "generating": gen is not None and not gen.done,
        "event_count": len(gen.events) if gen else 0,
    }


@router.get("/{chat_id}/interpreter")
async def interpreter_status(chat_id: str):
    """Check interpreter status for this chat."""
    session = interp.get_session(chat_id)
    gen = _active.get(chat_id)
    return {
        "running": session is not None and session.is_running,
        "executing": gen is not None and not gen.done,
    }


@router.post("/{chat_id}/interpreter/restart")
async def restart_interpreter(chat_id: str):
    """Restart the interpreter for this chat."""
    await interp.destroy(chat_id)
    return {"ok": True}


# ── Tool execution ────────────────────────────────────────────────
# All tool implementations live in tools.py and are shared between the
# integrated agent (here) and the MCP server.

from . import tools as _tools


async def _execute_tool(chat_id: str, name: str, args: dict, workspace: str,
                        gen: GenerationState) -> dict:
    """Wrap shared tool execution with SSE streaming for tool_output events."""

    async def on_line(line: str):
        gen.append(f"event: tool_output\ndata: {json.dumps({'line': line})}\n\n")

    return await _tools.execute_tool(chat_id, name, args, on_line=on_line)
