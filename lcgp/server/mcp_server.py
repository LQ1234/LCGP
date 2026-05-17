"""MCP (Model Context Protocol) server exposing the same tools as the
integrated chat agent.

Run with:
    python -m lcgp.server.mcp_server

Connects via stdio. To register with Claude Desktop / other MCP clients,
add to ~/.claude.json or claude_desktop_config.json:

  {
    "mcpServers": {
      "lcgp": {
        "command": "<path-to-ffs-env>/bin/python",
        "args": ["-m", "lcgp.server.mcp_server"],
        "env": {
          "PYTHONPATH": "<path-to-LCGP-repo>"
        }
      }
    }
  }

The server reuses lcgp.server.tools so the tool implementations are
identical to the integrated agent.
"""

from __future__ import annotations

import asyncio
import base64
import os
import sys

# Ensure project root is on path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp import types

from lcgp.server import tools as _tools

# Single MCP session id (one MCP client = one session)
MCP_SESSION_ID = "mcp_session"


def build_server() -> Server:
    server = Server("lcgp")

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        return [
            types.Tool(
                name=t["name"],
                description=t["description"],
                inputSchema=t["input_schema"],
            )
            for t in _tools.TOOL_SCHEMAS
        ]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict) -> list[types.TextContent | types.ImageContent]:
        result = await _tools.execute_tool(MCP_SESSION_ID, name, arguments)

        content: list = []
        # Use llm_images (subset for LLMs) — debug paths from the python
        # interpreter aren't sent inline.
        for img_path in result.get("llm_images", []) or []:
            try:
                ext = os.path.splitext(img_path)[1].lower()
                if ext in (".png", ".jpg", ".jpeg", ".gif", ".webp"):
                    with open(img_path, "rb") as f:
                        b64 = base64.b64encode(f.read()).decode()
                    mime = {
                        ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                        ".gif": "image/gif", ".webp": "image/webp",
                    }[ext]
                    content.append(types.ImageContent(type="image", data=b64, mimeType=mime))
            except Exception as e:
                content.append(types.TextContent(type="text", text=f"[image load failed: {img_path}: {e}]"))

        content.append(types.TextContent(type="text", text=result.get("output", "")))
        return content

    return server


async def main():
    server = build_server()
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options(),
        )


if __name__ == "__main__":
    asyncio.run(main())
