"""
Test inverse kinematics in MuJoCo simulation with orientation control.

Demonstrates both position and orientation IK:
  1. Jaw yaw sweep: same reach point, rotating jaw direction
  2. Approach tilt sweep: same reach point, tilting approach angle
  3. Combined random targets with orientation visualization
"""

import time
import mujoco
import mujoco.viewer
import numpy as np
from so101_mujoco_utils import (
    set_initial_pose, send_position_command, move_to_pose, hold_position,
    show_target, get_ee_pose
)
from so101_inverse_kinematics import get_inverse_kinematics, verify_ik

m = mujoco.MjModel.from_xml_path('../model/scene.xml')
d = mujoco.MjData(m)

initial_config = {
    'shoulder_pan': 0.0, 'shoulder_lift': 0.0, 'elbow_flex': 0.0,
    'wrist_flex': 0.0, 'wrist_roll': 0.0, 'gripper': 0
}
set_initial_pose(d, initial_config)
send_position_command(d, initial_config)
mujoco.mj_forward(m, d)

site_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")


def run_ik_demo(viewer, tgt_pos, tgt_rot, label=""):
    """Solve IK, show target marker, move arm, print result."""
    show_target(viewer, tgt_pos, tgt_rot, geom_offset=0)
    viewer.sync()

    ik = get_inverse_kinematics(tgt_pos, tgt_rot, m, d, gripper=50.0)
    _, _, pe, re, jaw_err, tilt_err = verify_ik(ik, tgt_pos, tgt_rot, m, d)
    print(f"  {label}: pos_err={pe:.4f}m  rot_err={re:.4f}rad  "
          f"jaw_yaw_err={jaw_err:.1f}°  tilt_err={tilt_err:.1f}°  "
          f"pan={ik['shoulder_pan']:+.1f}°  roll={ik['wrist_roll']:+.1f}°")

    move_to_pose(m, d, viewer, ik, 1.0)

    # Show achieved orientation marker (green = target, keep showing)
    ee_pos, ee_rot = get_ee_pose(m, d)
    show_target(viewer, ee_pos, ee_rot, geom_offset=3)
    viewer.sync()

    hold_position(m, d, viewer, ik, 1.5)
    return ik


with mujoco.viewer.launch_passive(m, d) as viewer:
    print("Waiting for viewer...")
    for _ in range(100):
        mujoco.mj_step(m, d)
        viewer.sync()
        time.sleep(0.01)

    # ── Demo 1: Jaw yaw sweep ──
    print("\n=== Demo 1: Jaw yaw sweep (same position, rotating jaw) ===")
    # Generate a reachable position with moderate joint angles
    d.qpos[:] = [0, np.deg2rad(40), np.deg2rad(-20),
                  np.deg2rad(70), 0, 0]
    mujoco.mj_forward(m, d)
    base_pos = d.site_xpos[site_id].copy()

    set_initial_pose(d, initial_config)
    mujoco.mj_forward(m, d)

    for pan in [-60, -30, 0, 30, 60]:
        # Get target from FK with this pan
        d.qpos[:] = [np.deg2rad(pan), np.deg2rad(40), np.deg2rad(-20),
                      np.deg2rad(70), 0, 0]
        mujoco.mj_forward(m, d)
        tgt_pos = d.site_xpos[site_id].copy()
        tgt_rot = d.site_xmat[site_id].reshape(3, 3).copy()

        run_ik_demo(viewer, tgt_pos, tgt_rot, f"yaw≈{pan:+d}°")

    # ── Demo 2: Approach tilt sweep ──
    print("\n=== Demo 2: Approach tilt sweep (wrist_roll) ===")
    for roll in [-45, -20, 0, 20, 45]:
        d.qpos[:] = [0, np.deg2rad(40), np.deg2rad(-20),
                      np.deg2rad(70), np.deg2rad(roll), 0]
        mujoco.mj_forward(m, d)
        tgt_pos = d.site_xpos[site_id].copy()
        tgt_rot = d.site_xmat[site_id].reshape(3, 3).copy()

        run_ik_demo(viewer, tgt_pos, tgt_rot, f"tilt≈{roll:+d}°")

    # ── Demo 3: Random pose targets ──
    print("\n=== Demo 3: Random position + orientation targets ===")
    while viewer.is_running():
        for i in range(5):
            # Random joint config within 50% of limits
            q_rand = np.zeros(6)
            for j in range(5):
                q_rand[j] = np.random.uniform(m.jnt_range[j, 0] * 0.5,
                                               m.jnt_range[j, 1] * 0.5)
            d.qpos[:] = q_rand
            mujoco.mj_forward(m, d)
            tgt_pos = d.site_xpos[site_id].copy()
            tgt_rot = d.site_xmat[site_id].reshape(3, 3).copy()

            run_ik_demo(viewer, tgt_pos, tgt_rot, f"random {i+1}")

        if not viewer.is_running():
            break

    print("Demo complete!")
