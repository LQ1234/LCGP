"""Shared tool implementations used by both the integrated chat agent
and the MCP server. This is the single source of truth for tool definitions
and their execution logic.

The integrated chat agent wraps these for SSE streaming.
The MCP server wraps these for the MCP protocol.
"""

from __future__ import annotations

import asyncio
import os
from typing import Awaitable, Callable

from . import interpreter as interp


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")


# ── Tool schema definitions ──────────────────────────────────────
# Single source of truth — used by LLM client (OpenAI/Anthropic),
# the integrated agent, and the MCP server.

TOOL_SCHEMAS = [
    {
        "name": "python_interpreter",
        "description": "Execute Python code in the persistent interpreter session. The session preserves state between calls.",
        "input_schema": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python code to execute",
                }
            },
            "required": ["code"],
        },
    },
    {
        "name": "python_interpreter_async",
        "description": "Execute Python code in the interpreter but return immediately without waiting for it to finish. Use this to start long-running operations (like find_world_points or depth inference) while you continue generating the next code block. The output of async blocks is prepended to the next python_interpreter call. Multiple async calls queue up sequentially.",
        "input_schema": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python code to execute asynchronously",
                }
            },
            "required": ["code"],
        },
    },
    {
        "name": "read_file",
        "description": "Read a file from the workspace. Images are returned as visual content. Text files return their content.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "File path relative to workspace, or absolute path",
                }
            },
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "Write text content to a file in the workspace.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path relative to workspace"},
                "content": {"type": "string", "description": "Content to write"},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "take_picture",
        "description": "Capture a photo from the stereo camera (rotated rectified left image). Returns the image inline so you can see the current state of the workspace. Use this to check the result of a robot action, find objects, or inspect the scene.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "take_wrist_picture",
        "description": "Capture a photo from the wrist-mounted camera (mounted on the gripper). The wrist camera looks along the gripper's approach direction and is useful for fine alignment and verification when the gripper is close to an object.",
        "input_schema": {"type": "object", "properties": {}},
    },
]


# ── Async execution queue (per session) ──────────────────────────
# When python_interpreter_async is called, code starts running immediately
# in the background. The next sync python_interpreter call waits for all
# pending async tasks to finish and prepends their output.

_pending_async: dict[str, list[asyncio.Task]] = {}
_pending_async_outputs: dict[str, list[tuple[str, list[str]]]] = {}


def _extract_image_paths(text: str) -> list[str]:
    """Find <path/to/file.ext> markers for image/PLY files."""
    paths = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("<") and stripped.endswith(">"):
            p = stripped[1:-1]
            if any(p.endswith(ext) for ext in [".png", ".jpg", ".jpeg", ".ply"]):
                paths.append(p)
    return paths


def workspace_for(session_id: str) -> str:
    """Get workspace directory for a session."""
    workspace = os.path.join(DATA_DIR, "workspaces", session_id)
    os.makedirs(workspace, exist_ok=True)
    return workspace


# ── Tool implementations ─────────────────────────────────────────

async def execute_python(
    session_id: str,
    code: str,
    on_line: Callable[[str], Awaitable[None]] | None = None,
) -> dict:
    """Execute Python code synchronously (waits for completion).
    Drains any pending async tasks first, prepending their output.

    Returns dict with:
      - output: combined stdout/stderr text
      - images: file paths printed via `<path>` markers (for user UI display)
      - llm_images: empty for python_interpreter — debug paths are NOT sent
        to the LLM as inline images, only the text output is.
    """
    session = await interp.get_or_create(session_id)

    # Wait for pending async tasks
    pending = _pending_async.pop(session_id, [])
    if pending:
        print(f"[TOOLS] Waiting for {len(pending)} async task(s) for {session_id}...")
        for task in pending:
            if not task.done():
                await task

    # Collect async outputs
    async_results = _pending_async_outputs.pop(session_id, [])
    all_async_output = ""
    images: list[str] = []
    for async_out, async_imgs in async_results:
        if async_out:
            all_async_output += async_out + "\n"
            images.extend(async_imgs)
            if on_line:
                for line in async_out.splitlines():
                    await on_line(line)

    # Run the sync code
    async def line_handler(line: str):
        for p in _extract_image_paths(line):
            images.append(p)
        if on_line:
            await on_line(line)

    output = await session.execute(code, on_line=line_handler)

    if all_async_output:
        output = all_async_output + output

    return {"output": output, "images": images, "llm_images": []}


async def execute_python_async(session_id: str, code: str) -> dict:
    """Queue Python code to run asynchronously in the background."""
    session = await interp.get_or_create(session_id)

    if session_id not in _pending_async:
        _pending_async[session_id] = []
        _pending_async_outputs[session_id] = []

    idx = len(_pending_async_outputs[session_id])
    _pending_async_outputs[session_id].append(("", []))

    async def run_bg():
        images: list[str] = []

        async def on_line(line: str):
            for p in _extract_image_paths(line):
                images.append(p)

        result = await session.execute(code, on_line=on_line)
        _pending_async_outputs[session_id][idx] = (result, images)
        print(f"[TOOLS] Async block {idx} done for {session_id} ({len(result)} chars)")

    task = asyncio.create_task(run_bg())
    _pending_async[session_id].append(task)

    return {
        "output": (
            "Running in background. IMPORTANT: Your next python_interpreter call "
            "MUST include ALL the code that uses these results (extracting variables, "
            "computing values, AND all movement commands) in a single block. Do NOT "
            "make a separate call just to read/print the results — that blocks and "
            "defeats the purpose of async."
        ),
    }


async def read_file_tool(session_id: str, path: str) -> dict:
    workspace = workspace_for(session_id)
    if not os.path.isabs(path):
        path = os.path.join(workspace, path)

    if not os.path.isfile(path):
        return {"output": f"File not found: {path}"}

    ext = os.path.splitext(path)[1].lower()
    if ext in (".png", ".jpg", ".jpeg", ".gif", ".webp"):
        return {"output": f"[Image: {path}]", "images": [path], "llm_images": [path]}

    try:
        with open(path) as f:
            content = f.read()
        return {"output": content}
    except Exception as e:
        return {"output": f"Error reading file: {e}"}


async def write_file_tool(session_id: str, path: str, content: str) -> dict:
    workspace = workspace_for(session_id)
    if not os.path.isabs(path):
        path = os.path.join(workspace, path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(content)
    return {"output": f"Written {len(content)} bytes to {path}"}


async def take_picture_tool(session_id: str) -> dict:
    """Capture from the stereo camera."""
    from .camera import get_manager
    workspace = workspace_for(session_id)
    try:
        mgr = get_manager()
        capture = mgr.capture_full_res(workspace, prefix="llm_capture")
        if "image_path" in capture:
            img_path = capture["image_path"]
            return {"output": f"Photo captured: {img_path}",
                    "images": [img_path], "llm_images": [img_path]}
        return {"output": "Camera capture failed: no frame available"}
    except Exception as e:
        return {"output": f"Camera capture failed: {e}"}


async def take_wrist_picture_tool(session_id: str) -> dict:
    """Capture from the wrist-mounted camera."""
    from .wrist_camera import get_wrist_manager
    workspace = workspace_for(session_id)
    try:
        mgr = get_wrist_manager()
        capture = mgr.capture(workspace, prefix="wrist_capture")
        if "image_path" in capture:
            img_path = capture["image_path"]
            return {"output": f"Wrist camera photo captured: {img_path}",
                    "images": [img_path], "llm_images": [img_path]}
        return {"output": "Wrist camera capture failed: " + capture.get("error", "unknown")}
    except Exception as e:
        return {"output": f"Wrist camera capture failed: {e}"}


async def execute_tool(
    session_id: str,
    name: str,
    args: dict,
    on_line: Callable[[str], Awaitable[None]] | None = None,
) -> dict:
    """Top-level dispatcher. Returns {output, images?}."""
    if name == "python_interpreter":
        return await execute_python(session_id, args.get("code", ""), on_line=on_line)
    if name == "python_interpreter_async":
        return await execute_python_async(session_id, args.get("code", ""))
    if name == "read_file":
        return await read_file_tool(session_id, args.get("path", ""))
    if name == "write_file":
        return await write_file_tool(session_id, args.get("path", ""), args.get("content", ""))
    if name == "take_picture":
        return await take_picture_tool(session_id)
    if name == "take_wrist_picture":
        return await take_wrist_picture_tool(session_id)
    return {"output": f"Unknown tool: {name}"}
