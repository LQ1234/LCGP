"""Camera manager: MJPEG stream and full-res capture."""

from __future__ import annotations

import asyncio
import os
import threading
import time
from typing import AsyncIterator

import cv2
import numpy as np
from fastapi import APIRouter, Response
from fastapi.responses import StreamingResponse

router = APIRouter(prefix="/api/camera", tags=["camera"])

# Singleton instance, set during lifespan
_manager: CameraManager | None = None


def get_manager() -> CameraManager:
    assert _manager is not None, "CameraManager not initialized"
    return _manager


class CameraManager:
    """Manages the stereo camera with continuous frame grabbing."""

    def __init__(self, stereo_client=None):
        self._cap: cv2.VideoCapture | None = None
        self._stereo = stereo_client
        self._lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._running = False
        self._thread: threading.Thread | None = None
        # Rectification state
        self._rectify_maps = None
        self._params = None

    def start(self):
        if self._stereo is not None:
            self._rectify_maps, self._params = self._stereo.get_rectify_maps()
            cap_w = self._params["cap_width"]
            cap_h = self._params["cap_height"]
        else:
            cap_w, cap_h = 1280, 960

        # Identify the stereo camera by capability: it's the only one that
        # produces a side-by-side wide aspect frame at the requested resolution.
        # Allow override via LCGP_STEREO_CAMERA_INDEX env var.
        env_idx = os.environ.get("LCGP_STEREO_CAMERA_INDEX")
        chosen_idx = None
        if env_idx is not None:
            try:
                chosen_idx = int(env_idx)
            except ValueError:
                pass

        if chosen_idx is not None:
            print(f"[CAMERA] Using LCGP_STEREO_CAMERA_INDEX={chosen_idx}")
            self._cap = cv2.VideoCapture(chosen_idx)
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, cap_w * 2)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cap_h)
        else:
            # Probe indices: pick the one whose frame is wide-aspect (stereo)
            # at the requested resolution.
            chosen_cap = None
            for probe_idx in range(6):
                cap = cv2.VideoCapture(probe_idx)
                if not cap.isOpened():
                    cap.release()
                    continue
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, cap_w * 2)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cap_h)
                ret, frame = cap.read()
                if not ret or frame is None:
                    cap.release()
                    continue
                h, w = frame.shape[:2]
                if w >= 2 * h:
                    print(f"[CAMERA] Found stereo camera at index {probe_idx} ({w}x{h})")
                    chosen_cap = cap
                    chosen_idx = probe_idx
                    break
                else:
                    print(f"[CAMERA] Probe idx {probe_idx}: {w}x{h} not stereo aspect")
                    cap.release()

            self._cap = chosen_cap

        if self._cap is None or not self._cap.isOpened():
            print("WARNING: Could not open stereo camera. Stream will be unavailable.")
            self._cap = None
            return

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
        """Continuously grab frames to keep the buffer fresh."""
        while self._running and self._cap and self._cap.isOpened():
            ret, frame = self._cap.read()
            if ret:
                with self._lock:
                    self._latest_frame = frame
            time.sleep(0.03)  # ~30fps grab rate

    def _get_latest_frame(self) -> np.ndarray | None:
        with self._lock:
            return self._latest_frame.copy() if self._latest_frame is not None else None

    def _rectify_left(self, frame: np.ndarray) -> np.ndarray:
        """Rectify and return the left image from a side-by-side frame."""
        if self._stereo is not None and self._rectify_maps is not None:
            rect_left, _ = self._stereo.rectify(frame)
            return rect_left
        # Fallback: just take the left half
        h, w = frame.shape[:2]
        return frame[:, : w // 2]

    def get_stream_frame(self) -> bytes | None:
        """Get a JPEG-encoded rotated rectified left frame for streaming."""
        frame = self._get_latest_frame()
        if frame is None:
            return None
        left = self._rectify_left(frame)
        rotated = cv2.rotate(left, cv2.ROTATE_180)
        # Downscale for streaming
        h, w = rotated.shape[:2]
        if w > 640:
            scale = 640 / w
            rotated = cv2.resize(rotated, (640, int(h * scale)))
        _, jpeg = cv2.imencode(".jpg", rotated, [cv2.IMWRITE_JPEG_QUALITY, 70])
        return jpeg.tobytes()

    def capture_full_res(self, save_dir: str, prefix: str = "capture") -> dict:
        """Capture full-res frame. Returns paths dict."""
        frame = self._get_latest_frame()
        if frame is None:
            return {"error": "No camera frame available"}

        ts = int(time.time() * 1000)
        os.makedirs(save_dir, exist_ok=True)

        # Save raw side-by-side frame
        raw_path = os.path.join(save_dir, f"{prefix}_{ts}_raw.png")
        cv2.imwrite(raw_path, frame)

        # Rectify left and rotate
        left = self._rectify_left(frame)
        rotated = cv2.rotate(left, cv2.ROTATE_180)
        img_path = os.path.join(save_dir, f"{prefix}_{ts}.png")
        cv2.imwrite(img_path, rotated)

        return {
            "image_path": img_path,
            "raw_path": raw_path,
            "timestamp": ts,
        }

    @property
    def raw_frame(self) -> np.ndarray | None:
        return self._get_latest_frame()


# ── Routes ────────────────────────────────────────────────────────

async def _mjpeg_generator() -> AsyncIterator[bytes]:
    mgr = get_manager()
    while True:
        jpeg = mgr.get_stream_frame()
        if jpeg:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            )
        await asyncio.sleep(0.1)  # ~10fps


@router.get("/stream")
async def camera_stream():
    return StreamingResponse(
        _mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@router.post("/capture")
async def camera_capture():
    mgr = get_manager()
    data_dir = os.path.join(os.path.dirname(__file__), "..", "..", "data", "captures")
    result = mgr.capture_full_res(data_dir)
    return result
