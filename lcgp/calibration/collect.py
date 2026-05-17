"""
Calibration data collection for the SO-101 arm with stereo camera.

Moves the real arm through a grid of fiducial positions at multiple approach
angles, captures a stereo image at each pose (after settling), and saves
everything to data/calibration/:
  - raw_XX.png / left_XX.png / right_XX.png
  - calibration.json

The fiducial is on-axis to the gripper at 22.3 mm from the gripperframe site,
so IK is solved with ignore_gripper_off_axis=True and tool_offset=0.0223.

Usage:
    python -m lcgp.calibration.collect [--server https://localhost:8443]
"""

import argparse
import json
import math
import os
import time

import cv2
import numpy as np

from ..so101.analytical_kinematics import solve_inverse_kinematics, solve_forward_kinematics
from ..so101.arm import SO101Arm
from ..stereo.client import StereoClient

# ── Grid config ──────────────────────────────────────────────────
X_USER_CM = [-20, -15, -10, 5, 0, 5, 10, 15, 20]
Y_USER_CM = [-15, -20, -25]
Z_USER_CM = [2,5,  8]

# Approach angles in the z-rotational plane (radians)
# -pi/2 = straight down, -pi/4 = 45° tilt, 0 = forward
APPROACH_ANGLES = [-math.pi / 2, -math.pi / 4, 0.0]

ROTATION = np.array([0.0, 1.0, 0.0])  # +y MuJoCo = +x user
TOOL_OFFSET = 0.0223  # 22.3 mm — fiducial distance from gripperframe site

SETTLE_TIME = 2.0
MOVE_TIME = 2.0

CALIBRATION_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "calibration")


def user_to_mujoco(x_cm, y_cm, z_cm):
    return np.array([-y_cm / 100.0, x_cm / 100.0, z_cm / 100.0])


def capture_frame(cap):
    """Capture a single frame from the camera, flushing stale buffers."""
    for _ in range(5):
        cap.grab()
    ret, frame = cap.read()
    return frame if ret else None


def main():
    parser = argparse.ArgumentParser(description="Calibration data collection")
    parser.add_argument('--server', default='https://localhost:8443',
                        help='Stereo server URL')
    parser.add_argument('--headless', action='store_true',
                        help='Run without GUI windows')
    args = parser.parse_args()
    headless = args.headless

    os.makedirs(CALIBRATION_DIR, exist_ok=True)

    # ── Pre-solve IK for all grid points × approach angles ───────
    print("Pre-solving IK for grid points at multiple angles...")
    reachable = []
    total = 0
    for angle in APPROACH_ANGLES:
        angle_deg = math.degrees(angle)
        for x_cm in X_USER_CM:
            for y_cm in Y_USER_CM:
                for z_cm in Z_USER_CM:
                    total += 1
                    pos_mj = user_to_mujoco(x_cm, y_cm, z_cm)
                    ik = solve_inverse_kinematics(
                        pos_mj,
                        target_angle=angle,
                        target_rot=ROTATION,
                        ignore_gripper_off_axis=True,
                        tool_offset=TOOL_OFFSET,
                    )
                    if ik is None:
                        print(f"  ({x_cm:+4d},{y_cm:+4d},{z_cm:+2d}) @{angle_deg:+.0f}°  SKIP")
                        continue
                    print(f"  ({x_cm:+4d},{y_cm:+4d},{z_cm:+2d}) @{angle_deg:+.0f}°  OK")
                    reachable.append((x_cm, y_cm, z_cm, angle, pos_mj, ik))

    print(f"\n{len(reachable)}/{total} poses reachable.\n")

    # ── Setup stereo camera ──────────────────────────────────────
    client = StereoClient(args.server)
    _, params = client.get_rectify_maps()
    CAP_WIDTH = params['cap_width']
    CAP_HEIGHT = params['cap_height']

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAP_WIDTH * 2)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAP_HEIGHT)
    assert cap.isOpened(), "Failed to open stereo camera"

    # ── Setup real arm (no move-to-zero) ─���───────────────────────
    arm = SO101Arm()
    arm.connect()

    calibration_data = []

    try:
        for idx, (x_cm, y_cm, z_cm, angle, pos_mj, ik) in enumerate(reachable):
            angle_deg = math.degrees(angle)
            label = f"[{idx+1}/{len(reachable)}] ({x_cm:+4d},{y_cm:+4d},{z_cm:+2d}) @{angle_deg:+.0f}°"

            ik_closed = dict(ik, gripper=0)

            print(f"{label}  Moving...")
            arm.move_to_raw(ik_closed, duration=MOVE_TIME)

            print(f"{label}  Settling {SETTLE_TIME}s...")
            time.sleep(SETTLE_TIME)

            frame = capture_frame(cap)
            if frame is None:
                print(f"{label}  CAPTURE FAILED, skipping")
                continue

            rect_left, rect_right = client.rectify(frame)

            raw_path = os.path.join(CALIBRATION_DIR, f"raw_{idx:03d}.png")
            left_path = os.path.join(CALIBRATION_DIR, f"left_{idx:03d}.png")
            right_path = os.path.join(CALIBRATION_DIR, f"right_{idx:03d}.png")
            cv2.imwrite(raw_path, frame)
            cv2.imwrite(left_path, rect_left)
            cv2.imwrite(right_path, rect_right)

            actual_pos = arm.get_position_raw()

            fk = solve_forward_kinematics(
                ik, tool_offset=TOOL_OFFSET, ignore_gripper_off_axis=True,
            )
            fk_actual = solve_forward_kinematics(
                actual_pos, tool_offset=TOOL_OFFSET, ignore_gripper_off_axis=True,
            )

            sample = {
                "index": idx,
                "grid_user_cm": [x_cm, y_cm, z_cm],
                "approach_angle_rad": angle,
                "target_mujoco_m": pos_mj.tolist(),
                "fk_tip_m": fk['tool'].tolist(),
                "fk_tip_actual_m": fk_actual['tool'].tolist(),
                "joints_commanded_deg": {k: ik_closed[k] for k in
                    ["shoulder_pan", "shoulder_lift", "elbow_flex",
                     "wrist_flex", "wrist_roll", "gripper"]},
                "joints_actual_deg": actual_pos,
                "raw_image": f"raw_{idx:03d}.png",
                "left_image": f"left_{idx:03d}.png",
                "right_image": f"right_{idx:03d}.png",
            }
            calibration_data.append(sample)

            if not headless:
                preview = cv2.resize(np.hstack([rect_left, rect_right]), (0, 0), fx=0.5, fy=0.5)
                cv2.putText(preview, label, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.imshow("Captured", preview)
                cv2.waitKey(1)

            print(f"{label}  Saved.")
            if headless:
                print(f"<{left_path}>")

        json_path = os.path.join(CALIBRATION_DIR, "calibration.json")
        with open(json_path, "w") as f:
            json.dump(calibration_data, f, indent=2)

        print(f"\nCalibration complete: {len(calibration_data)} samples saved to {CALIBRATION_DIR}/")

        if not headless:
            print("Press Q to exit.")
            while cv2.waitKey(100) & 0xFF != ord('q'):
                pass

    finally:
        arm.disconnect()
        cap.release()
        if not headless:
            cv2.destroyAllWindows()
        print("Done.")


if __name__ == "__main__":
    main()
