"""LCGP FastAPI server — main entry point."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

# Load .env file
_env_path = os.path.join(os.path.dirname(__file__), "..", "..", ".env")
if os.path.isfile(_env_path):
    with open(_env_path) as _f:
        for _line in _f:
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _key, _, _val = _line.partition("=")
                os.environ.setdefault(_key.strip(), _val.strip())

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import camera as camera_mod
from .camera import CameraManager, router as camera_router
from .settings import router as settings_router
from .files import router as files_router
from .chat import router as chat_router
from .calibration import router as calibration_router
from .wrist_camera import router as wrist_router, get_wrist_manager
from .mcp_status import router as mcp_status_router

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Create data directories
    for subdir in ["chats", "workspaces", "memories", "captures"]:
        os.makedirs(os.path.join(DATA_DIR, subdir), exist_ok=True)

    # Initialize camera manager
    stereo_client = None
    try:
        from ..stereo.client import StereoClient
        stereo_client = StereoClient("https://localhost:8443")
    except Exception as e:
        print(f"WARNING: Could not create StereoClient: {e}")

    mgr = CameraManager(stereo_client)
    camera_mod._manager = mgr
    mgr.start()
    print("Camera manager started")

    # Start wrist camera manager
    wrist = get_wrist_manager()
    if wrist.is_open:
        print(f"Wrist camera started at index {wrist.index}")
    else:
        print("Wrist camera not available")

    yield

    mgr.stop()
    print("Camera manager stopped")
    wrist.stop()

    # Cleanup interpreters
    from .interpreter import cleanup_all
    await cleanup_all()


app = FastAPI(title="LCGP Server", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3939", "http://127.0.0.1:3939",
                   "http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(camera_router)
app.include_router(settings_router)
app.include_router(files_router)
app.include_router(chat_router)
app.include_router(calibration_router)
app.include_router(wrist_router)
app.include_router(mcp_status_router)


@app.get("/api/health")
async def health():
    return {"status": "ok"}


@app.get("/api/system-prompt")
async def get_rendered_prompt():
    from .system_prompt import build_system_prompt, get_default_system_prompt
    return {
        "rendered": build_system_prompt("/tmp"),
        "default": get_default_system_prompt(),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("lcgp.server.main:app", host="0.0.0.0", port=8000, reload=True)
