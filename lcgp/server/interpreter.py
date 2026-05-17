"""Python interpreter subprocess management.

Instead of interactive Python (-i), runs a custom REPL script that:
- Reads code blocks between START/END sentinels
- Executes via exec() — no prompts, no echo, no expression printing
- Streams output line by line via a callback for live display
"""

from __future__ import annotations

import asyncio
import base64
import os
import textwrap
from typing import Callable, Awaitable

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

SENTINEL = "__LCGP_EXEC_DONE__"
START_MARKER = "__LCGP_EXEC_START__"
END_MARKER = "__LCGP_EXEC_END__"

FFS_PYTHON = "/opt/homebrew/Caskroom/miniconda/base/envs/ffs/bin/python"

# The custom REPL script that runs inside the subprocess
REPL_SCRIPT = textwrap.dedent('''\
    import sys, traceback

    # Read setup code (everything before the first sentinel)
    _setup_lines = []
    for _line in sys.stdin:
        if _line.strip() == "__LCGP_EXEC_DONE__":
            break
        _setup_lines.append(_line)
    exec(compile("".join(_setup_lines), "<setup>", "exec"), globals())
    print("__LCGP_EXEC_DONE__", flush=True)

    # Main REPL loop
    while True:
        # Wait for START marker
        for _line in sys.stdin:
            if _line.strip() == "__LCGP_EXEC_START__":
                break
        else:
            break  # EOF

        # Read code until END marker
        _code_lines = []
        for _line in sys.stdin:
            if _line.strip() == "__LCGP_EXEC_END__":
                break
            _code_lines.append(_line)
        else:
            break  # EOF

        _code = "".join(_code_lines)
        try:
            exec(compile(_code, "<code>", "exec"), globals())
        except BaseException:
            traceback.print_exc()

        sys.stdout.flush()
        sys.stderr.flush()
        print("__LCGP_EXEC_DONE__", flush=True)
''')

_sessions: dict[str, InterpreterSession] = {}


class InterpreterSession:
    def __init__(self, chat_id: str, workspace_path: str):
        self.chat_id = chat_id
        self.workspace_path = workspace_path
        self._proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self._cancelled = False

    async def start(self):
        os.makedirs(self.workspace_path, exist_ok=True)

        python = FFS_PYTHON if os.path.isfile(FFS_PYTHON) else "python"

        env = {**os.environ}
        for key in list(env.keys()):
            if 'ITERM' in key or 'VSCODE' in key:
                env.pop(key, None)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env["TERM"] = "dumb"

        self._proc = await asyncio.create_subprocess_exec(
            python, "-u", "-c", REPL_SCRIPT,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            cwd=self.workspace_path,
            env=env,
        )
        self._cancelled = False
        print(f"[INTERP] Started interpreter pid={self._proc.pid} for {self.chat_id}")

        # Send setup code (terminated by sentinel)
        setup = textwrap.dedent(f"""\
            import sys, os
            sys.path.insert(0, {PROJECT_ROOT!r})
            os.environ['LCGP_LLM_MODE'] = '1'
            os.environ['LCGP_WORKSPACE'] = {self.workspace_path!r}
            os.chdir({self.workspace_path!r})
            import warnings; warnings.filterwarnings('ignore')
            import numpy as np
            import cv2
            import requests as _req
            import urllib3; urllib3.disable_warnings()
            def capture_frame():
                r = _req.post('http://localhost:8000/api/camera/capture', verify=False)
                d = r.json()
                if 'error' in d:
                    raise RuntimeError(d['error'])
                return cv2.imread(d['raw_path'])
            import asyncio as _asyncio
            _loop = _asyncio.new_event_loop()
            def run_async(coro):
                return _loop.run_until_complete(coro)
        """)
        setup += f"{SENTINEL}\n"
        self._proc.stdin.write(setup.encode())
        await self._proc.stdin.drain()

        output = await self._read_until_sentinel()
        print(f"[INTERP] Setup done: {output[:200]!r}")

    async def _read_until_sentinel(self, timeout: float = 120.0,
                                    on_line: Callable[[str], Awaitable[None]] | None = None) -> str:
        """Read stdout until sentinel. Calls on_line for each line if provided."""
        collected = []
        try:
            deadline = asyncio.get_event_loop().time() + timeout
            while asyncio.get_event_loop().time() < deadline:
                if self._cancelled:
                    return "\n".join(collected)
                if self._proc is None or self._proc.stdout is None:
                    return "\n".join(collected) + "\n[Process gone]"

                remaining = deadline - asyncio.get_event_loop().time()
                try:
                    line_bytes = await asyncio.wait_for(
                        self._proc.stdout.readline(),
                        timeout=min(remaining, 2.0),
                    )
                except asyncio.TimeoutError:
                    continue
                except asyncio.CancelledError:
                    return "\n".join(collected)

                if not line_bytes:
                    return "\n".join(collected) + "\n[Process exited]"

                line = line_bytes.decode("utf-8", errors="replace").rstrip("\n").rstrip("\r")

                if SENTINEL in line:
                    return "\n".join(collected)

                collected.append(line)
                if on_line:
                    await on_line(line)

        except asyncio.CancelledError:
            return "\n".join(collected)
        except Exception as e:
            collected.append(f"[Error: {e}]")

        return "\n".join(collected) + f"\n[Timeout after {timeout:.0f}s]"

    async def execute(self, code: str,
                      on_line: Callable[[str], Awaitable[None]] | None = None) -> str:
        """Execute code. If on_line is provided, calls it for each output line as it arrives."""
        if self._proc is None or self._proc.returncode is not None:
            await self.start()

        async with self._lock:
            print(f"[INTERP] Execute ({len(code)} chars) for {self.chat_id}")
            self._cancelled = False

            # Send START marker, code, END marker
            payload = f"{START_MARKER}\n{code}\n{END_MARKER}\n"
            try:
                self._proc.stdin.write(payload.encode())
                await self._proc.stdin.drain()
            except (BrokenPipeError, ConnectionResetError):
                return "ERROR: Interpreter process has crashed. Restart needed."

            output = await self._read_until_sentinel(timeout=120.0, on_line=on_line)
            print(f"[INTERP] Done ({len(output)} chars): {output[:300]!r}")
            return output

    def cancel(self):
        self._cancelled = True

    async def stop(self):
        if self._proc and self._proc.returncode is None:
            self._cancelled = True
            try:
                self._proc.terminate()
                await asyncio.wait_for(self._proc.wait(), timeout=3)
            except (asyncio.TimeoutError, ProcessLookupError):
                try:
                    self._proc.kill()
                except ProcessLookupError:
                    pass
        self._proc = None
        print(f"[INTERP] Stopped interpreter for {self.chat_id}")

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.returncode is None


async def get_or_create(chat_id: str) -> InterpreterSession:
    if chat_id in _sessions and _sessions[chat_id].is_running:
        return _sessions[chat_id]
    workspace = os.path.join(DATA_DIR, "workspaces", chat_id)
    session = InterpreterSession(chat_id, workspace)
    await session.start()
    _sessions[chat_id] = session
    return session


async def destroy(chat_id: str):
    if chat_id in _sessions:
        await _sessions[chat_id].stop()
        del _sessions[chat_id]


def get_session(chat_id: str) -> InterpreterSession | None:
    s = _sessions.get(chat_id)
    return s if s and s.is_running else None


def has_session(chat_id: str) -> bool:
    return chat_id in _sessions and _sessions[chat_id].is_running


async def cleanup_all():
    for session in list(_sessions.values()):
        await session.stop()
    _sessions.clear()
