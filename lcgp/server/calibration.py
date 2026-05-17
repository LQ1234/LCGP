"""Calibration router: PTY-based routine execution with WebSocket terminal."""

from __future__ import annotations

import asyncio
import collections
import fcntl
import json
import os
import pty
import signal
import struct
import subprocess
import termios

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from .models import CalibrationRoutine, RoutineParam, RunRoutineRequest

router = APIRouter(prefix="/api/calibration", tags=["calibration"])

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# ── Routine definitions ──────────────────────────────────────────

ROUTINES = [
    CalibrationRoutine(
        id="camera",
        name="Camera Calibration",
        description="Calibrate camera-to-world transform using 5 fiducial points on coordinate axes",
        params=[
            RoutineParam(name="server", label="Stereo Server URL", default="https://localhost:8443"),
        ],
    ),
    CalibrationRoutine(
        id="collect",
        name="Data Collection",
        description="Move arm through grid of poses and capture stereo images at each",
        params=[
            RoutineParam(name="server", label="Stereo Server URL", default="https://localhost:8443"),
        ],
    ),
    CalibrationRoutine(
        id="detect",
        name="Ball Detection",
        description="Detect calibration ball positions from stereo images using LLM",
        params=[
            RoutineParam(name="server", label="Stereo Server URL", default="https://localhost:8443"),
            RoutineParam(name="debug_index", label="Debug Index (optional)", default=""),
        ],
    ),
    CalibrationRoutine(
        id="fit",
        name="Transform Fit",
        description="Fit arm-to-world transform using RANSAC from detected calibration points",
        params=[
            RoutineParam(name="type", label="Transform Type", default="affine", type="select"),
            RoutineParam(name="optimize_zeros", label="Optimize Joint Zeros", default="false", type="checkbox"),
            RoutineParam(name="visualize", label="Visualize Result", default="false", type="checkbox"),
            RoutineParam(name="server", label="Stereo Server URL", default="https://localhost:8443"),
        ],
    ),
    CalibrationRoutine(
        id="stereo_test",
        name="Stereo Test",
        description="Capture a stereo image and generate a point cloud to test the stereo pipeline",
        params=[
            RoutineParam(name="server", label="Stereo Server URL", default="https://localhost:8443"),
        ],
    ),
    CalibrationRoutine(
        id="device_check",
        name="Device Check",
        description="Detect all hardware devices (cameras, robot arm, stereo server) and verify calibration files",
        params=[
            RoutineParam(name="server", label="Stereo Server URL", default="https://localhost:8443"),
        ],
    ),
    CalibrationRoutine(
        id="wrist_test",
        name="Wrist Camera Test",
        description="Move arm to a known pose and capture images at +/- 1 cm in each axis to determine wrist camera rotation/flip",
        params=[],
    ),
]

# ── Active process state ──────────────────────────────────────────

class ProcessState:
    def __init__(self):
        self.pid: int | None = None
        self.master_fd: int | None = None
        self.output_buffer: collections.deque = collections.deque(maxlen=10000)
        self.routine_id: str | None = None
        self.running: bool = False


_state = ProcessState()
_ws_connections: list[WebSocket] = []


@router.get("/routines")
async def list_routines():
    return ROUTINES


@router.post("/run")
async def run_routine(body: RunRoutineRequest):
    if _state.running:
        return {"error": "A routine is already running. Abort it first."}

    routine = next((r for r in ROUTINES if r.id == body.routine_id), None)
    if routine is None:
        return {"error": f"Unknown routine: {body.routine_id}"}

    # Use ffs conda python directly (conda run buffers output)
    FFS_PYTHON = "/opt/homebrew/Caskroom/miniconda/base/envs/ffs/bin/python"
    python = FFS_PYTHON if os.path.isfile(FFS_PYTHON) else "python"

    # Build command
    module = f"lcgp.calibration.{body.routine_id}"
    cmd_parts = [python, "-u", "-m", module, "--headless"]

    params = body.params
    if params.get("server"):
        cmd_parts.extend(["--server", params["server"]])
    if body.routine_id == "detect" and params.get("debug_index"):
        cmd_parts.extend(["--debug_index", params["debug_index"]])
    if body.routine_id == "fit":
        if params.get("type"):
            cmd_parts.extend(["--type", params["type"]])
        if params.get("optimize_zeros") == "true":
            cmd_parts.append("--optimize_zeros")
        if params.get("visualize") == "true":
            cmd_parts.append("--visualize")

    # Spawn with PTY
    master_fd, slave_fd = pty.openpty()

    # Set terminal size
    winsize = struct.pack("HHHH", 40, 120, 0, 0)
    fcntl.ioctl(slave_fd, termios.TIOCSWINSZ, winsize)

    proc = subprocess.Popen(
        cmd_parts,
        stdin=slave_fd,
        stdout=slave_fd,
        stderr=slave_fd,
        cwd=PROJECT_ROOT,
        close_fds=True,
        env={**os.environ, "PYTHONUNBUFFERED": "1", "TERM": "xterm-256color"},
    )
    os.close(slave_fd)

    # Make master_fd non-blocking
    flags = fcntl.fcntl(master_fd, fcntl.F_GETFL)
    fcntl.fcntl(master_fd, fcntl.F_SETFL, flags | os.O_NONBLOCK)

    _state.pid = proc.pid
    _state.master_fd = master_fd
    _state.output_buffer.clear()
    _state.routine_id = body.routine_id
    _state.running = True

    # Start background reader
    asyncio.get_event_loop().create_task(_read_pty_output(proc))

    return {"ok": True, "pid": proc.pid, "routine": body.routine_id}


async def _read_pty_output(proc: subprocess.Popen):
    """Read from PTY master and broadcast to WebSocket clients."""
    master_fd = _state.master_fd
    if master_fd is None:
        return

    loop = asyncio.get_event_loop()

    try:
        while _state.running:
            try:
                data = await asyncio.wait_for(
                    loop.run_in_executor(None, _read_fd, master_fd),
                    timeout=0.5,
                )
                if data:
                    _state.output_buffer.append(data)
                    # Broadcast to connected WebSockets
                    for ws in list(_ws_connections):
                        try:
                            await ws.send_text(data)
                        except Exception:
                            _ws_connections.remove(ws)
            except asyncio.TimeoutError:
                pass
            except OSError:
                break

            # Check if process has ended
            if proc.poll() is not None:
                # Final read
                try:
                    while True:
                        data = _read_fd(master_fd)
                        if not data:
                            break
                        _state.output_buffer.append(data)
                        for ws in list(_ws_connections):
                            try:
                                await ws.send_text(data)
                            except Exception:
                                pass
                except OSError:
                    pass
                break
    finally:
        _state.running = False
        if master_fd is not None:
            try:
                os.close(master_fd)
            except OSError:
                pass
        _state.master_fd = None

        exit_msg = f"\r\n\x1b[90m[Process exited with code {proc.returncode}]\x1b[0m\r\n"
        _state.output_buffer.append(exit_msg)
        for ws in list(_ws_connections):
            try:
                await ws.send_text(exit_msg)
            except Exception:
                pass


def _read_fd(fd: int) -> str:
    """Read available data from file descriptor."""
    try:
        data = os.read(fd, 4096)
        return data.decode("utf-8", errors="replace")
    except (OSError, BlockingIOError):
        return ""


@router.post("/abort")
async def abort_routine():
    if _state.pid and _state.running:
        try:
            os.kill(_state.pid, signal.SIGTERM)
            await asyncio.sleep(1)
            try:
                os.kill(_state.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        except ProcessLookupError:
            pass
        _state.running = False
        return {"ok": True}
    return {"ok": False, "message": "No routine running"}


@router.get("/status")
async def routine_status():
    return {
        "running": _state.running,
        "routine_id": _state.routine_id,
        "pid": _state.pid,
    }


@router.websocket("/terminal")
async def terminal_ws(ws: WebSocket):
    await ws.accept()
    _ws_connections.append(ws)

    try:
        # Send buffered output
        for chunk in _state.output_buffer:
            await ws.send_text(chunk)

        # Bidirectional relay
        while True:
            try:
                data = await asyncio.wait_for(ws.receive_text(), timeout=1.0)
                # Write to PTY
                if _state.master_fd is not None and _state.running:
                    os.write(_state.master_fd, data.encode())
            except asyncio.TimeoutError:
                continue
            except WebSocketDisconnect:
                break
    except Exception:
        pass
    finally:
        if ws in _ws_connections:
            _ws_connections.remove(ws)
