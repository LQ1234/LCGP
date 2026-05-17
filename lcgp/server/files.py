"""File serving for workspace and calibration data."""

from __future__ import annotations

import os

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

router = APIRouter(prefix="/api/files", tags=["files"])

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
CALIBRATION_DIR = os.path.join(PROJECT_ROOT, "lcgp", "data", "calibration")

# Allowed base directories for file serving
ALLOWED_BASES = [DATA_DIR, CALIBRATION_DIR, PROJECT_ROOT]

MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".ply": "application/octet-stream",
    ".npz": "application/octet-stream",
    ".json": "application/json",
    ".yaml": "text/yaml",
    ".txt": "text/plain",
    ".csv": "text/csv",
}


@router.get("/{file_path:path}")
async def serve_file(file_path: str):
    # Try as absolute path first
    if os.path.isabs(file_path) and os.path.isfile(file_path):
        abs_path = os.path.abspath(file_path)
        # Verify it's under an allowed base
        if any(abs_path.startswith(base) for base in ALLOWED_BASES):
            return _serve(abs_path)

    # Try relative to project root
    candidate = os.path.abspath(os.path.join(PROJECT_ROOT, file_path))
    if os.path.isfile(candidate):
        if any(candidate.startswith(base) for base in ALLOWED_BASES):
            return _serve(candidate)

    # Try relative to data dir
    candidate = os.path.abspath(os.path.join(DATA_DIR, file_path))
    if os.path.isfile(candidate):
        return _serve(candidate)

    raise HTTPException(404, f"File not found: {file_path}")


def _serve(abs_path: str) -> FileResponse:
    ext = os.path.splitext(abs_path)[1].lower()
    media_type = MIME_TYPES.get(ext, "application/octet-stream")
    return FileResponse(abs_path, media_type=media_type)
