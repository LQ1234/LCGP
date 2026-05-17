"""Wrist-mounted camera manager (4K USB Camera).

Separate from the stereo CameraManager. Captures single images, applies
configured rotation/flip transformations needed for the image to match
the gripper's coordinate frame.

Identifies the 4K USB Camera by name via macOS system_profiler /
ffmpeg AVFoundation enumeration, then opens it with the AVFoundation
backend at the corresponding index.
"""

from __future__ import annotations

import asyncio
import os
import re
import subprocess
import sys
import threading
import time
from typing import AsyncIterator

import cv2
import numpy as np
import yaml
from fastapi import APIRouter
from fastapi.responses import StreamingResponse

router = APIRouter(prefix="/api/wrist", tags=["wrist_camera"])

WRIST_CAMERA_NAME = "4K USB Camera"

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
WRIST_CONFIG_PATH = os.path.join(DATA_DIR, "wrist_camera.yaml")


def _avfoundation_index_by_name(name_substring: str) -> int | None:
    """On macOS, list AVFoundation video devices and find the index of one
    whose name contains the given substring. Returns None if not found or
    on non-macOS."""
    if sys.platform != "darwin":
        return None
    try:
        # ffmpeg writes the device list to stderr
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-f", "avfoundation",
             "-list_devices", "true", "-i", ""],
            capture_output=True, text=True, timeout=10,
        )
        out = (proc.stderr or "") + (proc.stdout or "")
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None

    # Parse lines like:  [AVFoundation indev @ ...] [0] 4K USB Camera
    # Stop after we hit "AVFoundation audio devices:"
    in_video = False
    for line in out.splitlines():
        if "AVFoundation video devices:" in line:
            in_video = True
            continue
        if "AVFoundation audio devices:" in line:
            break
        if not in_video:
            continue
        m = re.search(r"\[(\d+)\]\s+(.+?)$", line)
        if m and name_substring.lower() in m.group(2).lower():
            return int(m.group(1))
    return None


_manager: WristCameraManager | None = None


def get_wrist_manager() -> WristCameraManager:
    global _manager
    if _manager is None:
        _manager = WristCameraManager()
        _manager.start()
    return _manager


def load_wrist_config() -> dict:
    """Load the persisted wrist camera config (rotation/flip)."""
    if os.path.isfile(WRIST_CONFIG_PATH):
        with open(WRIST_CONFIG_PATH) as f:
            return yaml.safe_load(f) or {}
    return {}


def save_wrist_config(cfg: dict):
    os.makedirs(os.path.dirname(WRIST_CONFIG_PATH), exist_ok=True)
    with open(WRIST_CONFIG_PATH, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)


class WristCameraManager:
    """Background-thread wrist camera capture."""

    def __init__(self):
        self._cap: cv2.VideoCapture | None = None
        self._index: int | None = None
        self._lock = threading.Lock()
        self._latest: np.ndarray | None = None
        self._running = False
        self._thread: threading.Thread | None = None
        self._config: dict = load_wrist_config()

    def _open_camera(self) -> int | None:
        """Open the wrist camera (4K USB Camera) by capability — it's the only
        camera on the system that supports 4K (3840x2160) resolution.

        Order of preference:
          1. LCGP_WRIST_CAMERA_INDEX env var (force)
          2. Probe each candidate index, pick the one that actually does 4K
        """
        env_idx = os.environ.get("LCGP_WRIST_CAMERA_INDEX")
        if env_idx is not None:
            try:
                cap = cv2.VideoCapture(int(env_idx), cv2.CAP_AVFOUNDATION)
                if cap.isOpened():
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        h, w = frame.shape[:2]
                        print(f"[WRIST] Opened env-override index {env_idx} ({w}x{h})")
                        self._cap = cap
                        self._index = int(env_idx)
                        return self._index
                cap.release()
            except (ValueError, cv2.error):
                pass

        # Probe candidate indices and find the one that supports 4K.
        # Stereo (3D USB Camera) maxes out at 2560x960. C920 maxes at 1920x1080.
        # MacBook Pro at ~1920x1080 too. Only 4K USB Camera supports 3840x2160.
        TARGET_W, TARGET_H = 3840, 2160
        candidates_to_probe = list(range(6))

        best: tuple[int, int, int] | None = None  # (idx, w, h)
        for idx in candidates_to_probe:
            cap = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
            if not cap.isOpened():
                cap.release()
                continue

            # Try to set 4K
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, TARGET_W)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, TARGET_H)
            ret, frame = cap.read()
            if not ret or frame is None:
                cap.release()
                continue
            h, w = frame.shape[:2]

            # Reject side-by-side stereo aspect
            if w >= 2 * h:
                print(f"[WRIST] Probe idx {idx}: stereo aspect ({w}x{h}) — skip")
                cap.release()
                continue

            print(f"[WRIST] Probe idx {idx}: max actual {w}x{h}")

            # Keep the highest-resolution non-stereo camera
            if best is None or (w * h) > (best[1] * best[2]):
                if best is not None:
                    pass  # previous best had a cap object; we already released it
                self._maybe_release_best(best)
                best = (idx, w, h)
                self._cap = cap  # tentatively keep this open
                self._index = idx
                continue

            cap.release()

        if best is None or self._cap is None:
            return None

        idx, w, h = best
        # Strict check: it should be at least close to 4K to be "the 4K USB Camera"
        if w < TARGET_W * 0.9 or h < TARGET_H * 0.9:
            print(f"[WRIST] WARNING: best camera at idx {idx} is {w}x{h}, "
                  f"not 4K — this may not be the 4K USB Camera")

        print(f"[WRIST] Selected wrist camera at AVFoundation index {idx} ({w}x{h})")
        # Persist the resolved index
        if self._config.get("device_index") != idx:
            self._config["device_index"] = idx
            save_wrist_config(self._config)

        # For streaming we don't need 4K — drop to a manageable resolution
        # to reduce CPU/bandwidth. The PROP set after open may not take effect
        # on all cameras, so use whatever the camera gives.
        return idx

    def _maybe_release_best(self, best):
        """Release the previously held best camera so we can keep a new one."""
        if best is not None and self._cap is not None:
            self._cap.release()
            self._cap = None
            self._index = None

    def start(self):
        idx = self._open_camera()
        if idx is None:
            print("[WRIST] WARNING: No wrist camera found")
            return
        # Reduce capture resolution for stream/capture (1280x720 is plenty)
        # — 4K was used only for identification.
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self._running = True
        self._thread = threading.Thread(target=self._grab_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)
        if self._cap:
            self._cap.release()
            self._cap = None

    def _grab_loop(self):
        while self._running and self._cap and self._cap.isOpened():
            ret, frame = self._cap.read()
            if ret:
                with self._lock:
                    self._latest = frame
            time.sleep(0.03)

    def _get_latest(self) -> np.ndarray | None:
        with self._lock:
            return self._latest.copy() if self._latest is not None else None

    def _apply_transform(self, frame: np.ndarray) -> np.ndarray:
        """Apply rotation/flip from config to align with gripper frame."""
        cfg = self._config
        rot = int(cfg.get("rotation_deg", 0))
        flip_h = bool(cfg.get("flip_horizontal", False))
        flip_v = bool(cfg.get("flip_vertical", False))

        if rot == 90:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif rot == 180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        elif rot == 270:
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)

        if flip_h and flip_v:
            frame = cv2.flip(frame, -1)
        elif flip_h:
            frame = cv2.flip(frame, 1)
        elif flip_v:
            frame = cv2.flip(frame, 0)

        return frame

    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    @property
    def index(self) -> int | None:
        return self._index

    @property
    def config(self) -> dict:
        return dict(self._config)

    def update_config(self, cfg: dict):
        self._config.update(cfg)
        save_wrist_config(self._config)

    def get_stream_frame(self) -> bytes | None:
        """JPEG-encoded frame for MJPEG stream."""
        frame = self._get_latest()
        if frame is None:
            return None
        frame = self._apply_transform(frame)
        h, w = frame.shape[:2]
        if w > 640:
            scale = 640 / w
            frame = cv2.resize(frame, (640, int(h * scale)))
        _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        return jpeg.tobytes()

    def capture(self, save_dir: str, prefix: str = "wrist") -> dict:
        """Capture and save a full-res frame. Returns dict with image_path."""
        if not self.is_open:
            return {"error": "wrist camera not available"}

        frame = self._get_latest()
        if frame is None:
            return {"error": "no wrist camera frame available"}

        frame = self._apply_transform(frame)
        ts = int(time.time() * 1000)
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, f"{prefix}_{ts}.png")
        cv2.imwrite(path, frame)
        return {"image_path": path, "timestamp": ts}

    def capture_raw(self, save_dir: str, prefix: str = "wrist_raw") -> dict:
        """Capture without applying the rotation/flip transform.
        Useful for the calibration test script."""
        if not self.is_open:
            return {"error": "wrist camera not available"}

        frame = self._get_latest()
        if frame is None:
            return {"error": "no wrist camera frame available"}

        ts = int(time.time() * 1000)
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, f"{prefix}_{ts}.png")
        cv2.imwrite(path, frame)
        return {"image_path": path, "timestamp": ts}


# ── Routes ────────────────────────────────────────────────────────

async def _wrist_mjpeg_generator() -> AsyncIterator[bytes]:
    mgr = get_wrist_manager()
    while True:
        jpeg = mgr.get_stream_frame()
        if jpeg:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            )
        await asyncio.sleep(0.1)


@router.get("/stream")
async def wrist_stream():
    return StreamingResponse(
        _wrist_mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@router.post("/capture")
async def wrist_capture(raw: bool = False, prefix: str = ""):
    mgr = get_wrist_manager()
    save_dir = os.path.join(DATA_DIR, "captures")
    if raw:
        return mgr.capture_raw(save_dir, prefix=prefix or "wrist_raw")
    return mgr.capture(save_dir, prefix=prefix or "wrist")


@router.get("/status")
async def wrist_status():
    mgr = get_wrist_manager()
    return {
        "available": mgr.is_open,
        "device_index": mgr.index,
        "config": mgr.config,
    }


@router.put("/config")
async def update_wrist_config(cfg: dict):
    mgr = get_wrist_manager()
    mgr.update_config(cfg)
    return {"ok": True, "config": mgr.config}
