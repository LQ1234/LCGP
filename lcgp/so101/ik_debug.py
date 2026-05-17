"""Debug script: move the real arm and show expected pose in MuJoCo."""

import time
import numpy as np
import mujoco
import mujoco.viewer

from .arm import SO101Arm, _load_arm_transform, _world_to_mujoco_pos, _world_to_mujoco_dir, TOOL_OFFSET
from .analytical_kinematics import solve_inverse_kinematics
from .matrix_fk import get_forward_kinematics
from .mujoco_utils import convert_to_list, show_target

# ── Target pose in world space ──
TARGET_POS = [0, 0, 1]
TARGET_DIR = [0, 0, -1]
TARGET_ROT = [1, 0, 0]
GRIPPER = 100

# ── Solve IK ──
A, A_inv, t_arm = _load_arm_transform()
mj_pos = _world_to_mujoco_pos(TARGET_POS, A_inv, t_arm)
mj_dir = _world_to_mujoco_dir(TARGET_DIR, A_inv)
mj_rot = _world_to_mujoco_dir(TARGET_ROT, A_inv)

print(f"World  pos={TARGET_POS}  dir={TARGET_DIR}  rot={TARGET_ROT}")
print(f"MuJoCo pos=[{mj_pos[0]:.4f},{mj_pos[1]:.4f},{mj_pos[2]:.4f}]"
      f"  dir=[{mj_dir[0]:.4f},{mj_dir[1]:.4f},{mj_dir[2]:.4f}]"
      f"  rot=[{mj_rot[0]:.4f},{mj_rot[1]:.4f},{mj_rot[2]:.4f}]")

ik = solve_inverse_kinematics(mj_pos, target_dir=mj_dir, target_rot=mj_rot, tool_offset=TOOL_OFFSET)
if ik is None:
    print("IK FAILED — target unreachable")
    exit(1)

print(f"\nIK joints: {', '.join(f'{k}={v:.1f}' for k, v in ik.items())}")

# Verify with FK
fk_pos, fk_rot_mat = get_forward_kinematics(ik)
print(f"\nFK verification:")
print(f"  pos  = [{fk_pos[0]:.4f},{fk_pos[1]:.4f},{fk_pos[2]:.4f}]")
print(f"  x-col (dir) = [{fk_rot_mat[0,0]:.4f},{fk_rot_mat[1,0]:.4f},{fk_rot_mat[2,0]:.4f}]")
print(f"  y-col (rot) = [{fk_rot_mat[0,1]:.4f},{fk_rot_mat[1,1]:.4f},{fk_rot_mat[2,1]:.4f}]")

# ── Move real arm ──
arm = SO101Arm()
arm.connect()
print("\nMoving real arm...")
arm.move_to(TARGET_POS, TARGET_DIR, TARGET_ROT, gripper=GRIPPER, duration=2.0)

time.sleep(0.5)
raw = arm.get_position_raw()
print(f"\nReal arm readback (raw): {', '.join(f'{k}={v:.1f}' for k, v in raw.items())}")
print(f"IK expected:             {', '.join(f'{k}={ik[k]:.1f}' for k in raw)}")

pos_w, dir_w, rot_w, grip = arm.get_position()
print(f"\nWorld readback: pos=[{pos_w[0]:.2f},{pos_w[1]:.2f},{pos_w[2]:.2f}]"
      f"  dir=[{dir_w[0]:.3f},{dir_w[1]:.3f},{dir_w[2]:.3f}]"
      f"  rot=[{rot_w[0]:.3f},{rot_w[1]:.3f},{rot_w[2]:.3f}]")
print(f"Expected:       pos={TARGET_POS}  dir={TARGET_DIR}  rot={TARGET_ROT}")

# ── Show in MuJoCo ──
print("\nLaunching MuJoCo viewer (IK solution)...")
import os
m = mujoco.MjModel.from_xml_path(os.path.join(os.path.dirname(__file__), "..", "data", "model", "scene.xml"))
d = mujoco.MjData(m)

# Set IK solution
ik_with_gripper = dict(ik)
ik_with_gripper["gripper"] = GRIPPER
d.qpos[:] = convert_to_list(ik_with_gripper)
mujoco.mj_forward(m, d)

with mujoco.viewer.launch_passive(m, d) as viewer:
    # Show target marker
    show_target(viewer, mj_pos, fk_rot_mat, geom_offset=0)
    viewer.sync()

    print("Viewer open. Close it to exit.")
    while viewer.is_running():
        time.sleep(0.05)

arm.disconnect()
