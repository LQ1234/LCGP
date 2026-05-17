"""
Client library for the FFS stereo depth estimation server.

Handles:
  - Fetching and caching rectification maps from the server
  - Local rectification of stereo frames (for live preview)
  - Sending frames to the server for depth inference

Usage:
    from stereo_client import StereoClient

    client = StereoClient("https://192.168.1.100:8443")
    maps, params = client.get_rectify_maps()

    # Local rectification for preview
    rect_left, rect_right = client.rectify(frame)

    # Server-side inference
    rect_left_hires, depth, H, W = client.infer(frame)
"""

import asyncio
import io
import ssl
import time as _time
import numpy as np
import cv2
import requests
import urllib3
import aiohttp
from ..llm_mode import is_llm_mode

# Suppress InsecureRequestWarning for self-signed certs
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


class StereoClient:
    def __init__(self, server_url):
        self.server_url = server_url.rstrip('/')
        self._maps = None
        self._params = None
        self._infer_sem = asyncio.Semaphore(1)

    def get_rectify_maps(self):
        """Fetch rectification maps and calibration params from the server.

        Returns:
            (maps, params) where maps is a dict of numpy arrays and
            params is a dict of scalar calibration values.
        """
        if is_llm_mode():
            print(f"[STEREO] Fetching rectification maps from {self.server_url}...")
        resp = requests.get(f"{self.server_url}/rectify_maps", verify=False)
        resp.raise_for_status()
        data = np.load(io.BytesIO(resp.content))
        self._maps = {
            'map_lx_s': data['map_lx_s'],
            'map_ly_s': data['map_ly_s'],
            'map_rx_s': data['map_rx_s'],
            'map_ry_s': data['map_ry_s'],
        }
        self._params = {
            'fx': float(data['fx']),
            'fy': float(data['fy']),
            'cx': float(data['cx']),
            'cy': float(data['cy']),
            'baseline': float(data['baseline']),
            'cap_width': int(data['cap_width']),
            'cap_height': int(data['cap_height']),
            'img_width': int(data['img_width']),
            'img_height': int(data['img_height']),
            'preview_scale': int(data['preview_scale']),
            'znear': float(data['znear']),
            'zfar': float(data['zfar']),
        }
        if is_llm_mode():
            print(f"[STEREO] Maps loaded. Resolution: {self._params['cap_width']}x{self._params['cap_height']}, baseline={self._params['baseline']:.4f}m")
        return self._maps, self._params

    @property
    def params(self):
        if self._params is None:
            self.get_rectify_maps()
        return self._params

    @property
    def maps(self):
        if self._maps is None:
            self.get_rectify_maps()
        return self._maps

    def rectify(self, frame):
        """Rectify a full-res side-by-side stereo frame locally using cached maps.

        Args:
            frame: BGR image of shape (CAP_HEIGHT, CAP_WIDTH*2, 3)

        Returns:
            (rect_left, rect_right) — rectified hi-res images
        """
        m = self.maps
        cw = self.params['cap_width']
        raw_left = frame[:, :cw]
        raw_right = frame[:, cw:]
        rect_left = cv2.remap(raw_left, m['map_lx_s'], m['map_ly_s'], cv2.INTER_LINEAR)
        rect_right = cv2.remap(raw_right, m['map_rx_s'], m['map_ry_s'], cv2.INTER_LINEAR)
        return rect_left, rect_right

    async def infer(self, frame):
        """Send a raw side-by-side stereo frame to the server for depth inference.

        Args:
            frame: BGR image of shape (CAP_HEIGHT, CAP_WIDTH*2, 3)

        Returns:
            (rect_left_hires, depth, H, W) where:
              - rect_left_hires: rectified left image at capture resolution (uint8)
              - depth: depth map at inference resolution (float64, H x W)
              - H, W: inference resolution dimensions
        """
        if is_llm_mode():
            print(f"[STEREO] Running depth inference ({frame.shape[1]}x{frame.shape[0]})...")
        _t0 = _time.time()
        _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        ssl_ctx = ssl.create_default_context()
        ssl_ctx.check_hostname = False
        ssl_ctx.verify_mode = ssl.CERT_NONE
        async with self._infer_sem:
            form = aiohttp.FormData()
            form.add_field('image', buf.tobytes(),
                           filename='frame.jpg', content_type='image/jpeg')
            timeout = aiohttp.ClientTimeout(total=600)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(f"{self.server_url}/inference",
                                        data=form, ssl=ssl_ctx) as resp:
                    resp.raise_for_status()
                    content = await resp.read()
        data = np.load(io.BytesIO(content))
        depth = data['depth']
        H, W = int(data['inference_height']), int(data['inference_width'])
        if is_llm_mode():
            dt = _time.time() - _t0
            valid = (depth > 0).sum()
            print(f"[STEREO] Inference done in {dt:.2f}s. Depth: {H}x{W}, {valid}/{H*W} valid pixels")
        return (data['rect_left'], depth, H, W)
