"""
Verify forward kinematics by comparing analytical FK vs MuJoCo FK
at random joint configurations, visualised in MuJoCo.

For each random config:
  - Set joints in MuJoCo (ground truth)
  - Compute analytical FK
  - Show both frames as markers (green = MuJoCo, red = analytical FK)
"""

import time
import mujoco
import mujoco.viewer
import numpy as np
from so101_mujoco_utils import set_initial_pose, send_position_command, show_target
from so101_forward_kinematics import get_forward_kinematics

m = mujoco.MjModel.from_xml_path('../model/scene.xml')
d = mujoco.MjData(m)

site_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")

JOINT_NAMES = ['shoulder_pan', 'shoulder_lift', 'elbow_flex',
               'wrist_flex', 'wrist_roll']

initial_config = {k: 0.0 for k in JOINT_NAMES}
initial_config['gripper'] = 50
set_initial_pose(d, initial_config)
send_position_command(d, initial_config)
mujoco.mj_forward(m, d)

print(f"{'#':>3}  {'joint config':>40}  {'pos_err':>10}  {'rot_err':>10}")
print("-" * 75)

with mujoco.viewer.launch_passive(m, d) as viewer:
    for _ in range(50):
        mujoco.mj_step(m, d)
        viewer.sync()
        time.sleep(0.01)
    time.sleep(10000)
    trial = 0
    while viewer.is_running():
        break
        trial += 1

        # Random joint angles within 80% of limits
        config = {'gripper': 50}
        for j, name in enumerate(JOINT_NAMES):
            lo = np.degrees(m.jnt_range[j, 0])
            hi = np.degrees(m.jnt_range[j, 1])
            config[name] = np.random.uniform(lo * 0.8, hi * 0.8)

        # Set in MuJoCo
        set_initial_pose(d, config)
        send_position_command(d, config)
        mujoco.mj_forward(m, d)

        # MuJoCo FK (ground truth)
        mj_pos = d.site_xpos[site_id].copy()
        mj_rot = d.site_xmat[site_id].reshape(3, 3).copy()

        # Analytical FK
        fk_pos, fk_rot = get_forward_kinematics(config)

        # Errors
        pos_err = np.linalg.norm(mj_pos - fk_pos)
        R_err = fk_rot @ mj_rot.T
        rot_err = np.arccos(np.clip((np.trace(R_err) - 1) / 2, -1, 1))

        jstr = ", ".join(f"{config[n]:+5.0f}" for n in JOINT_NAMES)
        print(f"{trial:3d}  [{jstr}]  {pos_err:10.6f}m  {rot_err:10.6f}r")

        # Show markers: green sphere = MuJoCo, red sphere = analytical FK
        mujoco.mjv_initGeom(
            viewer.user_scn.geoms[0],
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.012, 0, 0],
            pos=mj_pos.astype(np.float64),
            mat=np.eye(3).flatten().astype(np.float64),
            rgba=[0, 0.8, 0, 0.6])

        mujoco.mjv_initGeom(
            viewer.user_scn.geoms[1],
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.012, 0, 0],
            pos=fk_pos.astype(np.float64),
            mat=np.eye(3).flatten().astype(np.float64),
            rgba=[1, 0, 0, 0.6])

        viewer.user_scn.ngeom = 2

        viewer.sync()
        time.sleep(2.0)

    print("Done.")
