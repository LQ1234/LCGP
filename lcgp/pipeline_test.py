"""
Pipeline test: use camera + robot calibration to pick up a cube and move it.

1. Home position (looking down at workspace)
2. Wait for user confirmation
3. Take a picture and find the cube
4. Pick up the cube
5. Move it to (0, 0), drop it
6. Return to home and repeat

Usage:
    python -m lcgp.pipeline_test [--server https://localhost:8443]
"""

import argparse
import asyncio
import time

import cv2
import numpy as np

from .so101.arm import SO101Arm
from .stereo.client import StereoClient
from .llm.point_utils import find_world_points

# Home pose (from get_position when homed)
HOME_POS = np.array([-1.098, 3.731, 3.002])
HOME_DIR = np.array([-0.026, -0.726, -0.687])
HOME_ROT = np.array([-0.076, -0.747, 0.661])

DROP_POS = np.array([0.0, 0.0, 0.0])  # world cm

CUBE_SIZE_CM = 3.0
APPROACH_HEIGHT_CM = 5.0
CUBE_PROMPT = "Find the center of the front face of the red cube."


def capture_frame(cap):
    for _ in range(5):
        cap.grab()
    ret, frame = cap.read()
    return frame if ret else None


async def main():
    parser = argparse.ArgumentParser(description="Cube pickup pipeline test")
    parser.add_argument('--server', default='https://localhost:8443',
                        help='Stereo server URL')
    args = parser.parse_args()

    client = StereoClient(args.server)
    client.get_rectify_maps()
    params = client.params
    CAP_WIDTH = params['cap_width']
    CAP_HEIGHT = params['cap_height']

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAP_WIDTH * 2)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAP_HEIGHT)
    assert cap.isOpened(), "Failed to open camera"

    arm = SO101Arm()
    arm.connect()

    try:
        while True:
            # ── Go to home position ────────────────────────────────
            print("\nMoving to home position...")
            arm.move_to(HOME_POS, HOME_DIR, HOME_ROT, gripper=100, duration=2.0)
            time.sleep(1.0)

            # ── Wait for user ──────────────────────────────────────
            try:
                input("Place cube and press Enter to pick up (Ctrl+C to quit)...")
            except (KeyboardInterrupt, EOFError):
                break

            # ── Capture and find cube ──────────────────────────────
            print("Capturing image...")
            frame = capture_frame(cap)
            assert frame is not None, "Failed to capture frame"

            print("Finding cube face center...")
            results = await find_world_points(
                client, frame, [CUBE_PROMPT],
                debug=True, method="correction",
                debug_image_path="data/calibration/debug_pipeline.png"
            )

            result = results[0]
            face_pos = result["position"]
            face_normal = result["normal"]

            if face_pos is None:
                print("ERROR: Could not find cube face position (no depth)")
                continue

            face_pos[2] = 0.5  # snap to table level
            print(f"Cube face: [{face_pos[0]:.1f}, {face_pos[1]:.1f}, {face_pos[2]:.1f}] cm")

            # ── Compute approach direction ─────────────────────────
            target_dir = np.array([0.0, 0.0, -1.0])

            if face_normal is not None:
                target_rot = -face_normal
                target_rot[2] = 0.0
                rot_norm = np.linalg.norm(target_rot)
                if rot_norm < 1e-6:
                    target_rot = np.array([1.0, 0.0, 0.0])
                else:
                    target_rot /= rot_norm
            else:
                target_rot = np.array([1.0, 0.0, 0.0])

            above_pos = np.array([face_pos[0], face_pos[1],
                                  face_pos[2] + APPROACH_HEIGHT_CM])
            grasp_pos = np.array([face_pos[0], face_pos[1],
                                  CUBE_SIZE_CM / 2.0])

            # ── Pick up ────────────────────────────────────────────
            print("[1/6] Moving above cube (gripper open)...")
            ik = arm.move_to(above_pos, target_dir, target_rot,
                             gripper=100, duration=2.0)
            if ik is None:
                print("ERROR: IK failed for approach")
                continue
            time.sleep(0.5)

            print("[2/6] Lowering to grasp...")
            ik = arm.move_to(grasp_pos, target_dir, target_rot,
                             gripper=100, duration=1.0)
            if ik is None:
                print("ERROR: IK failed for grasp")
                continue
            time.sleep(0.5)

            print("[3/6] Closing gripper...")
            arm.move_to(grasp_pos, target_dir, target_rot,
                        gripper=0, duration=1.0)
            time.sleep(0.5)

            print("[4/6] Lifting...")
            arm.move_to(above_pos, target_dir, target_rot,
                        gripper=0, duration=1.5)
            time.sleep(0.5)

            # ── Move to drop position ──────────────────────────────
            drop_above = np.array([DROP_POS[0], DROP_POS[1],
                                   DROP_POS[2] + APPROACH_HEIGHT_CM])
            drop_low = np.array([DROP_POS[0], DROP_POS[1],
                                 CUBE_SIZE_CM / 2.0])
            drop_rot = np.array([1.0, 0.0, 0.0])

            print("[5/6] Moving to drop position...")
            arm.move_to(drop_above, target_dir, drop_rot,
                        gripper=0, duration=2.0)
            time.sleep(0.5)

            arm.move_to(drop_low, target_dir, drop_rot,
                        gripper=0, duration=1.0)
            time.sleep(0.3)

            print("[6/6] Dropping...")
            arm.move_to(drop_low, target_dir, drop_rot,
                        gripper=100, duration=0.5)
            time.sleep(0.5)

            # Lift away
            arm.move_to(drop_above, target_dir, drop_rot,
                        gripper=100, duration=1.0)

            print("Done! Returning to home...")

    finally:
        cap.release()
        arm.disconnect()


if __name__ == "__main__":
    asyncio.run(main())
