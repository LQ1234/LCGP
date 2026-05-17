"""MCP status endpoint — provides info to the frontend about the MCP server,
including how to register it with an MCP client (e.g., Claude Desktop)."""

from __future__ import annotations

import os
import sys

from fastapi import APIRouter

router = APIRouter(prefix="/api/mcp", tags=["mcp"])

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FFS_PYTHON = "/opt/homebrew/Caskroom/miniconda/base/envs/ffs/bin/python"


@router.get("/status")
async def mcp_status():
    """Return the configuration snippet users can paste into their
    MCP client config, plus the status of dependencies."""
    python_path = FFS_PYTHON if os.path.isfile(FFS_PYTHON) else sys.executable

    # Check whether mcp package is installed in the ffs env
    mcp_installed = False
    try:
        import mcp  # noqa: F401
        mcp_installed = True
    except ImportError:
        pass

    # Tool list
    from .tools import TOOL_SCHEMAS
    tools = [{"name": t["name"], "description": t["description"]} for t in TOOL_SCHEMAS]

    config_snippet = {
        "mcpServers": {
            "lcgp": {
                "command": python_path,
                "args": ["-m", "lcgp.server.mcp_server"],
                "env": {
                    "PYTHONPATH": PROJECT_ROOT,
                },
            }
        }
    }

    return {
        "python_path": python_path,
        "project_root": PROJECT_ROOT,
        "mcp_installed": mcp_installed,
        "command": [python_path, "-m", "lcgp.server.mcp_server"],
        "config_snippet": config_snippet,
        "tools": tools,
        "claude_desktop_config_path_macos": "~/Library/Application Support/Claude/claude_desktop_config.json",
        "claude_code_config_path": "~/.claude.json",
    }
