"""Wrist camera test.

Reads the current robot pose, computes ±1 cm offsets in the wrist camera's
image plane (using get_wrist_axes), moves to those positions and captures
images at each. Compare the 5 captures to determine the rotation/flip and
axis_mapping needed in data/wrist_camera.yaml.

Usage:
    python -m lcgp.calibration.wrist_test [--headless]

Requires the FastAPI backend to be running (camera capture is fetched via HTTP).
"""

import argparse
import os
import time

import numpy as np
import requests
import urllib3
urllib3.disable_warnings()

from ..so101.arm import SO101Arm

CALIBRATION_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "calibration")
BACKEND_URL = "http://localhost:8000"

DELTA_CM = 2.0
MOVE_DURATION = 1.5
SETTLE = 2.0


def _capture(label: str) -> str:
    """Capture a transformed wrist camera image via the running backend."""
    try:
        resp = requests.post(
            f"{BACKEND_URL}/api/wrist/capture",
            params={"prefix": f"wrist_test_{label}"},
            timeout=10,
        )
        result = resp.json()
    except Exception as e:
        print(f"  ERROR: cannot reach backend at {BACKEND_URL}: {e}")
        return ""
    if "error" in result:
        print(f"  ERROR: {result['error']}")
        return ""
    path = result.get("image_path", "")
    if path:
        print(f"  Saved: {path}")
        print(f"  <{path}>")
    return path


def _check_backend() -> bool:
    try:
        resp = requests.get(f"{BACKEND_URL}/api/wrist/status", timeout=5)
        data = resp.json()
        if not data.get("available"):
            print("ERROR: Wrist camera not available in the backend.")
            return False
        print(f"Wrist camera available (index {data.get('device_index')})")
        return True
    except Exception as e:
        print(f"ERROR: cannot reach backend at {BACKEND_URL}: {e}")
        print("       Make sure the FastAPI backend is running.")
        return False


def main():
    parser = argparse.ArgumentParser(description="Wrist camera test")
    parser.add_argument("--headless", action="store_true",
                        help="(unused — for consistency with other routines)")
    parser.parse_args()

    os.makedirs(CALIBRATION_DIR, exist_ok=True)

    print("Checking backend...")
    if not _check_backend():
        return

    print("Connecting to arm...")
    arm = SO101Arm()
    arm.connect()

    try:
        # 1. Read the current robot pose and current wrist-frame axes.
        center_pos, center_dir, center_rot, center_gripper = arm.get_position()
        cam_x_world, cam_y_world = arm.get_wrist_axes()

        print(f"\nCurrent pose:")
        print(f"  pos     = [{center_pos[0]:+.2f}, {center_pos[1]:+.2f}, {center_pos[2]:+.2f}] cm")
        print(f"  dir     = [{center_dir[0]:+.3f}, {center_dir[1]:+.3f}, {center_dir[2]:+.3f}]")
        print(f"  rot     = [{center_rot[0]:+.3f}, {center_rot[1]:+.3f}, {center_rot[2]:+.3f}]")
        print(f"  cam_x_world = [{cam_x_world[0]:+.3f}, {cam_x_world[1]:+.3f}, {cam_x_world[2]:+.3f}]")
        print(f"  cam_y_world = [{cam_y_world[0]:+.3f}, {cam_y_world[1]:+.3f}, {cam_y_world[2]:+.3f}]")

        # 2. Compute the 4 offset positions in wrist camera space.
        offsets = [
            ("center",  np.zeros(3)),
            ("plus_camx",  +DELTA_CM * cam_x_world),
            ("minus_camx", -DELTA_CM * cam_x_world),
            ("plus_camy",  +DELTA_CM * cam_y_world),
            ("minus_camy", -DELTA_CM * cam_y_world),
        ]

        # 3. Move to each offset and capture.
        for i, (label, off) in enumerate(offsets, start=1):
            target = center_pos + off
            print(f"\n[{i}/{len(offsets)}] {label}  "
                  f"target = [{target[0]:+.2f}, {target[1]:+.2f}, {target[2]:+.2f}]")
            ik = arm.move_to(target, center_dir, center_rot,
                             gripper=center_gripper, duration=MOVE_DURATION)
            if ik is None:
                print(f"  WARNING: IK failed for {label}, skipping")
                continue
            time.sleep(SETTLE)
            _capture(label)

        # Return to center
        arm.move_to(center_pos, center_dir, center_rot,
                    gripper=center_gripper, duration=MOVE_DURATION)

        print("\nDone! Compare the 5 images to determine the wrist camera transform.")

    finally:
        arm.disconnect()


if __name__ == "__main__":
    main()
